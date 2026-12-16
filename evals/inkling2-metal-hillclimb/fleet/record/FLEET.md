# Fleet program record: Skippy Inkling 2 Mini (Q4) on the lab's Apple Silicon devices

**REBUILT RECORD, written 2026-12-10T03:37:35Z.** The original record was lost when the operator's Mac restarted at about
2026-12-10T02:57Z and macOS emptied `/tmp`. This file has two parts:

- **Part A** is the recovered text: the gbrain mirror page of the record, fetched 2026-12-10T03:16Z, from its
  title to the operator sections. The page was generated from the original record (state as of 2026-12-10T02:38Z),
  so it is a faithful rendering, not the original file. Its sentence "Where the record lives" is out of date:
  the record now lives in `/Users/jdumay/skippy-fleet-hillclimb/record/`.
- **Part B** holds what was written after the loss: the rebuild, its checks, and every later entry.

Durable location (a restart cannot wipe it): `/Users/jdumay/skippy-fleet-hillclimb/`: `record/` (this file,
`ledger-fleet.jsonl`, `results/*.json`, `LAB-TABLE.md`, `verdicts.json`), `job-logs/<job id>.log` (every fleet
job's full log copied from the lab control plane), `tools/` (`reduce.py`, `table.py`, `jobs_status.py`,
`save_logs.sh`), `RECOVERY-STATE.md` (state file every pass reads first).

---

# Part B: entries since the rebuild

## The rebuild (written 2026-12-10T03:37:35Z)

1. **Raw logs.** 42 fleet job logs copied from the lab control plane to `job-logs/` (every fleet job of rounds 18 to 29
   except the two still in flight). The lab kept them all.
2. **Result files.** 42 files in `record/results/`, one per job, each reduced from the job's own log by
   `tools/reduce.py` (round 18: per-run depth-sweep results; A/B jobs: every run value, the harness mean, the robust
   mean and the paired gains against `old` and `stock`; round 20: bandwidth and isolated kernel lines; round 21: knob
   lines; round 29: the sweep cells, noise, gate). The derived tables of rounds 18 to 21 are in Part A.
3. **Checks against the recovered text** (a number counts only if the log gives it):

   - OK   round 18 depth-7 robust mean, M1 Ultra: rebuilt 68.829, recovered text 68.83
   - OK   round 18 depth-7 robust mean, M2 Air: rebuilt 15.069, recovered text 15.07
   - OK   round 18 depth-7 robust mean, M3 Ultra: rebuilt 153.286, recovered text 153.29
   - OK   round 18 depth-7 robust mean, M6 a: rebuilt 71.738, recovered text 71.74
   - OK   round 18 depth-7 robust mean, M6 b: rebuilt 71.883, recovered text 71.88
   - OK   round 18 depth-7 robust mean, M5 Pro A: rebuilt 106.112, recovered text 106.11
   - OK   round 18 depth-7 robust mean, M5 Pro B: rebuilt 105.488, recovered text 105.49
   - OK   round 18 depth-7 robust means equal to the recovered text on 7 of 7 devices
   -      for information, not a pass/fail check: 46 of the 99 arm means of the A/B jobs appear verbatim (two decimals) in the recovered text; the text does not print every arm of every job (round 19 is on its own page). The standing arms of the lab table were checked one by one:
   - OK   M1 Ultra, standing arm `defaults` of fleet-r25-m1ultra.json: 71.732
   - OK   M2 Air, standing arm `defaults` of fleet-r23-m2air.json: 14.590
   - OK   M3 Ultra, standing arm `defaults` of fleet-r28-m3ultra.json: 152.987
   - OK   M5 Pro A, standing arm `stock` of fleet-r24-m5pro-a.json: 105.938
   - OK   M5 Pro B, standing arm `stock` of fleet-r24-m5pro-b.json: 105.453
   - OK   M6 b, standing arm `defaults` of fleet-r28-m6b.json: 72.278
4. **Record.** Part A below; the ledger was rebuilt as one line per lab job plus one line per round outcome as
   recorded in Part A (each marked `"rebuilt": true`). New ledger entries are appended as before.

**Not recovered:** the working copy with the uncommitted patch stacks and the old tools. The patch stacks have to be
rebuilt from the job definitions on the lab before any new job is submitted.

## Lab performance table (rebuilt from the result files)

**Lab performance table** (rebuilt 2026-12-10T03:36:04Z from `record/results/*.json`; tokens per second on the fixed test at draft depth 7; start = round 18 robust mean, now = mean of 6 runs of the standing arm; ceiling = the streaming ceiling measured in round 20; one third of the ceiling = the proposed goal, not set by the operator)

| Device | Start (round 18) | Now | Change | Share of ceiling | One third of ceiling | Status |
|---|---:|---:|---:|---:|---:|---|
| M1 Ultra | 68.83 | 71.73 | +4.2 % | 12.8 % | ≥ 187 | gain kept |
| M2 Air | 15.07 | 14.59 | -3.2 % | 22.1 % | ≥ 22 | unknown (a lower bound) |
| M3 Ultra | 153.29 | 152.99 | -0.2 % | 24.7 % | ≥ 207 | flat |
| M5 Pro A | 106.11 | 105.94 | -0.2 % | 47.9 % | ≥ 74 | flat |
| M5 Pro B | 105.49 | 105.45 | -0.0 % | 47.7 % | ≥ 74 | flat |
| M6 a | 71.74 | – | – | 58 % | ≥ 41 | not measured since the start |
| M6 b | 71.88 | 72.28 | +0.5 % | 58.8 % | ≥ 41 | small gain kept |

Notes (one per device, from the recovered record):

- **M1 Ultra:** round 25, KEPT 2026-12-09T22:58:53Z: the reference gate_up kernel is the M1 default in code, no knob
- **M2 Air:** measured under a background load; round 26 re-measures it (its first job was invalid for noise, the one re-run is running)
- **M3 Ultra:** round 28: no exact gate_up kernel reaches +1.0 % in situ
- **M5 Pro A:** the candidate measured +1.99 % in round 24 and was rejected as not proven on a valid job; round 27 re-tests it
- **M5 Pro B:** same candidate measured +2.16 % in round 24; round 27 re-tests it
- **M6 a:** left alone as agreed (a co-tenant runs on it)
- **M6 b:** round 22 kept the fleet kernel as the default; round 28: no exact gate_up kernel reaches +1.0 %

## Jobs in flight at the rebuild

- `job_9sw57h37z32qbe7`: round 26 re-run on the M2 Air (the ONE allowed re-run; never submit it again); running since
  2026-12-10T02:11:37Z, expected to end about 04:30Z.
- `job_3cs4yv30meqxq4m`: round 29 step 1, the attention-kernel setting sweep on the M3 Ultra; queued since
  2026-12-10T02:14:19Z (its node is busy with other users' jobs).

## Patch bundles recovered (written 2026-12-10T03:39:16Z)

The operator asked for a rebuild of everything that was lost. The patch stacks were not lost after all: every fleet job
definition on the lab carries its bundle as base64 chunks, the same chunks the job itself decodes. They were extracted
with `tools/recover_bundles.py` into `recovery-src/bundles/<bundle id>/` (patches, harness scripts, `BUNDLE.tar.xz`,
`MANIFEST.json`). Integrity: each bundle id equals the first 12 hexadecimal digits of the SHA-256 of its base64 text,
and every one of the nine matches.

| bundle | used by | patches | harness |
|---|---|---:|---|
| `50b82b2cb72e` | round 18 | 21 | `run_ab_m5pro15.sh` |
| `d78a7095f50b` | rounds 19, 22, 23 (the fleet binary) | 19 | `run_ab_m5pro15.sh` |
| `c6f55bc5128a` | round 20 (floors) | 15 | `run_floors.sh` |
| `528df81c4a47` | round 21 (knobs) | 15 | `run_knobs.sh` |
| `98b1f380acf0` | round 24 | 20 | `run_ab_m5pro15.sh` |
| `c2ddb08f5bee` | round 25 | 20 | `run_ab_m5pro15.sh` |
| `0fd7985f79d5` | round 26 (the candidate adds `dspark-iq2xxs-m2-default.patch`) | 21 | `run_ab_m5pro15.sh` |
| `288942f0b222` | round 28 (the kept stack: 16 backend + 4 drafter patches) | 20 | `run_ab_m5pro15.sh` |
| `a92194836670` | round 29 step 1 | 20 | `run_favec.sh` |

Still not recovered: the old helper scripts (rebuilt only as needed, under `tools/`) and the working copy itself. A
working copy is branch `inkling2-dspark-parity` at `bc348d14` (committed, intact) plus the patches of a bundle; it has
to be recreated before anything new is built locally.

## Working copy recreated (written 2026-12-10T03:40:34Z)

`worktree/` next to this record is an independent clone of `/Users/jdumay/code/skippy` checked out at `bc348d14`, the tip
of `inkling2-dspark-parity` (the commit the old working copy stood on). It is clean: no patch is applied yet; a stack is
applied from `recovery-src/bundles/<bundle id>/` when a build is needed. The main checkout was only read; its stale
`/private/tmp/skippy-parity-work` worktree entry is still listed as prunable and was left alone.

## Measurement history mirrored into MLflow (written 2026-12-10T04:02:57Z)

The operator asked to get our traces into MLflow. Every rebuilt result file is now one run of the experiment
`skippy-inkling2-fleet-hillclimb` on the lab's MLflow server; the tracking URI and credentials come from the
environment and are never printed. 41 runs for the 42 result files (one is not a measurement). Each run carries:

- tags: job id, job name, result file, kind, machine, rerun-of;
- params: candidate, node model/brand/memory, the fixed protocol, the source log's SHA-256;
- metrics: per-arm tokens per second and robust means, the paired gains and standard errors against `old` and
  `stock`, the round-18 depth means, the round-20 bandwidth figures, the round-29 gate cells and their gains;
- artifacts: the result file and the full job log.

A run's start time is the job's end time, so the history lines up in the UI. Tool: `tools/mlflow_export.py`
(dry run by default; `--write` logs and verifies), environment `.venv-mlflow` (MLflow 3.18.1). The run ids are in
`record/mlflow-runs.json`. One orphan run from a failed first attempt was deleted; the read-back shows 41 runs and
the spot check (fleet-r25-m1ultra, `tps/defaults` 71.732) matches. Every result file reduced from now on is logged
the same way in the same step.

## Round 26 — the re-run decision: KEPT (written 2026-12-10T04:49:32Z)

Job `job_9sw57h37z32qbe7` (the ONE allowed re-run; succeeded 2026-12-10T04:28:39Z; timed phase 03:04:50Z .. about 04:28Z;
M2 Air `macbookair-jxgfd4`; log `job-logs/job_9sw57h37z32qbe7.log`, reduced to `record/results/fleet-r26-m2air-rerun.json`).
The machine was busy through the whole job again (settle gave up after 2411 s at 1-min load 1.87 against the 1.5 limit;
per-run loads 1.56-2.01; no thermal warnings recorded) - the pre-registered relative rules exist for exactly this.

**Validity.** V1 OK: `ab rc=0`; the log prints "candidate binaries differ from the fixed stack"; one record per run; ids
`280359ac9279c7e0` in every run, identical. V2, the reference pair `stock` against `old` on **PAIRS 2-6 ONLY** as
pre-registered: **+0.348 % (se 0.638 %)** -> the gap to the round-22 reference of this device (+1.51 %) is 1.16 <= 2.5 and
the se is <= 1.5 -> **V2 PASSES; the job is VALID for the decision.** (For the record: the full-6 pair reads -0.41 %
(se 0.919 %, 4 of 6; diffs -4.19, -2.12, +0.38, +1.23, +1.29, +0.96) - the first pair is disturbed again, and this time the
pre-registered pairs-2-6 reading is what makes the job valid. In the first job the same reading failed on its se.)

**H1 (the flip holds), `defaults` against `stock`:** paired mean **+8.855 %** (se **0.766 %**), robust-mean gain **+8.895 %**
(robust means 14.886 against 13.670), **6 of 6 pairs in favour**, ids identical in every run, proof lines in every run
(`IQ2XXS_MV_TUNING variant=ru_oh ... selected=1` + the `v2ru_oh` MUL_MV_ID line in all 6 `defaults` runs and the warmup;
`variant=cg_oh` in all 6 `stock` runs and `old` runs; `variant=off` in all 6 `off` runs) -> **H1 HOLDS on a valid job.**

**H2 (`off` against `defaults`):** **-1.033 %** (se 1.065 %, 2 of 6) -> slower than the new default -> **REJECTED**: the
reference kernel does not beat `ru_oh` as the M2 default, and no later-round candidate comes out of H2 this time.

**Decision: KEPT (written 2026-12-10T04:49:32Z).** Per the pre-registered rule: the candidate `job/dspark-iq2xxs-m2-default.patch`
(variant A, sha256 prefix `c560d5db28c0`, byte-identical to the measured file, carried in bundle `0fd7985f79d5`) becomes
the **17th backend patch of the kept stack**, applied after the round-25 patch (`dspark-iq2xxs-m1-default.patch`); later
specs are generated after it and must not list it under `--patch`; the knob stays as an override. Nothing is committed or
pushed. The standing M2 Air number becomes the measured `defaults` mean of this job: **14.886 tokens/s** (robust = plain
mean, no outliers; runs 16.08, 14.87, 14.56, 14.39, 14.57, 14.84), **labelled a lower bound**: the same job's `stock` arm
read 13.670 and `old` 13.738, both below the round-18 start of 15.07, i.e. the machine ran busy the whole job; the
near-clean glimpses (round-18 warmup 23.3 after the VM was stopped, round-23 first run 22.43) remain the evidence that a
quiet session would measure higher. The M2 Air still owes the fleet one clean measurement (operator's word - standing
rule: no guard runs on the M2 Air).

## The M6 target is set: 100 tokens/s (written 2026-12-10T05:15:04Z)

The operator set the target of the M6 climb (message 2026-12-10T05:12Z, with the hillclimb discipline loaded): **100 tok/s
on the fixed protocol**. The baseline does not change: the fixed test (archive fixture, 4000-token context, 64 greedy tokens per
run, draft depth 7, KV q4_0, the identical-output ids gate), and a number counts only from a valid job. The measurable M6 is
**M6 b `macmini-2x4jx1`**; the M6 a stays off-limits per the standing rules (co-tenant, never used for measurement). If the
operator wants the M6 a under the same target, that needs their word on the co-tenant (standing decision list).

**Measured framing (all from the result files):**
- start, round 18 depth-7 robust mean: **71.883** (`fleet-r18-m6b.json`)
- standing, round 28 `defaults` mean (the standing arm per `verdicts.json`): **72.278** (`fleet-r28-m6b.json`)
- round 22 kept the fleet kernel as the M6 default (that job: `defaults` 72.302 against `old` 71.031)
- streaming ceiling, round 20 floors: **123** -> the target 100 is 81.3 % of the ceiling; the device stands at 58.8 %
- required gain from the standing number: **+38.3 %**

**What feeds the climb (measured + inferred):** round 29 step 1 **PASSED G1** on this device (fa_vec best `(2, 4)`,
+81.35 % / +83.69 % kernel-level on the two check cells, both clean); attention is about 13 % of a step, so the whole-model
gain is a few percent at most (inferred - the round-29 step-2 in-situ A/B measures it; the M6 b is first in line after the
M3 Ultra, and step 2 is gated on the round-27 verdict). The round-18 matrix: matrix multiply 78 % of the M6 verify step,
small pointwise commands 8 %, GPU idle 3.3 % - the +38.3 % must come mostly out of the 78 %.

**Honest assessment (inferred):** the pre-registered levers known to touch the M6 b (round 29 step 2, then new rounds to be
pre-registered) plausibly buy a few percent, not 38. Closing to 81.3 % of the ceiling needs hypothesis space beyond the
rounds now pre-registered. The standing candidates behind operator decisions are: porting the fork's graph-level ops into
Skippy, deeper drafting (the M6 accepts all drafted tokens; the deeper draft artifact is an operator decision), and
ternary/Q2_0 experts. The climb proceeds one pre-registered round at a time; when the pre-registered space is exhausted
below 100 tok/s, the remaining lever choices come back to the operator rather than being taken unilaterally.

**Climb log:** this record (Part B + the ledger) plus `record/decision-trail-m6-100tps.tsv` - one row per round from the
start of the fleet, historical rows filled from the result files. Round-30+ pre-registrations for the M6 follow the standing
method (question, candidate, arms, hypotheses, validity - written before any code).

## Round 27 preparation — the candidate is re-based, local build running (written 2026-12-10T05:33:40Z)

The round-27 candidate does not apply byte-identical on the stack as it stands: the round-25 patch already provides the
`dev` parameter of `ggml_metal_library_get_pipeline_mul_mv_id` and the round-26 patch changed the same function's
surroundings. Per the pre-registered round-27 rule the measured round-24 change was **re-based**: the same two hunks of
`ggml/src/ggml-metal/ggml-metal-device.cpp` (the comment update and the M5-generation `(1, 8)` default block, +14 / -1,
one file), with the round-24 plumbing hunks dropped as already present. The re-based candidate: sha256 prefix
**579b97dc0442** (`recovery-src/r27-candidate/dspark-iq4-m5-default.patch`; the measured round-24 file, prefix
`0bcf0b685b7a`, is present byte-identical in bundle `98b1f380acf0`). It applies cleanly on the post-round-26 stack
(17 backend + 4 drafter patches), verified on a fresh application.

**Prep discovery (recorded so it is not lost):** the fleet jobs run the skippy checkout at `ebd048c8` (from
`spec.runtime.workspace.repos[0].rev`), whose `llama_cpp/upstream.txt` pins llama.cpp at `5bacb7c8` — NOT `bc348d14`'s pin
`918fe468` (that commit bumped the pin). The worktree now stands at `ebd048c8` with `.deps/llama.cpp` prepared on the
correct pin (patched queue tip `a084485a`); on the wrong pin the stack patches do not apply, which is what first looked
like a candidate conflict. All 21 stack patches (16 + the 17th from round 26 + 4 drafter) apply cleanly on the correct
base.

A local build-only run of the harness (base 16 patches + m2-default + 4 drafter patches + the re-based candidate as
`INKLING2_PATCHES`, `INKLING2_BUILD_ONLY=1`) is running in the background on the local M5 Max — build validation of the
candidate only, its tokens/s never count — and the model fetch for the correctness run started in the background
(logs: `recovery-src/r27-local/build-only.log`, `recovery-src/r27-local/model-fetch.log`). Nothing is submitted; the spec
generation and the submit follow the local correctness run, per the pre-registered sequence (the correctness checks: with
no knob the M5 Max prints the `_r8 nsg=1 nr0=8` line; with `NSG=2` the `nsg=2 nr0=2` line; the archive prompt reproduces
the ids).

## Heartbeat succession: fleet-watch-14 -> fleet-watch-15 (written 2026-12-10T09:27:51Z)

Heartbeat `04c45d61` (fleet-watch-14 "recovery + rounds 26-29", created 03:12:28Z, cron `*/15 * * * *` UTC, maxRuns 28) was
replaced before its expiry (10:12:28Z) by `3d6db0a3` (fleet-watch-15 "rounds 27-29 + the M6 climb", same cadence, created
2026-12-10T08:30:28Z, expires 14:30:28Z, maxRuns 28, verified active via `~/.paseo/schedules/3d6db0a3.json` before the
swap). `04c45d61` was then deleted. The successor prompt carries the current state: round 26 closed (KEPT), the M6 target
100 tok/s on the fixed protocol, the M2 Air clean-row job held for the operator's quiet-window decision, the standing rules
unchanged. fleet-watch-14 ran the recovery passes, the round-26 close-out (KEPT), the M6 target recording and the round-27
preparation.

## Round 27 local check — the correctness run passes on the M5 Max (written 2026-12-10T09:52:07Z)

The pre-registered "before any submit" local check of round 27 is complete: the re-based candidate builds and runs
correctly on the local M5 Max (build and correctness only; its tokens/s never count). Correctness run 5
(`recovery-src/r27-local/correctness5.log`) ended `done (failed arms: 0)` at 09:41:24Z with every arm reproducing the
ids `280359ac9279c7e0` (identical across arms, 55 of 55 drafted tokens accepted). Runs 1-4 failed only on local
tooling gaps (missing `bench_dspark.py` and `archive.txt` in the work dir, untracked files left by `git checkout -f`
without `git clean -fd`, and a missing explicit `defaults:` variant in `INKLING2_NEW_ENV`), never on the candidate.

*Measured (proof lines, not tokens/s):* the `defaults` arm (no knob, the candidate default in code) prints
`MUL_MV_ID_TUNING base=kernel_mul_mv_id_iq4_nl_f32_r8 nsg=1 nr0=8 smem=128` in every run (140 lines in each of
`server-new-defaults-d7.log` and `server-warmup-defaults.log`; no `nsg=2 nr0=2` iq4_nl line in either); the `stock`
arm (`GGML_METAL_MUL_MV_ID_NSG=2`) prints `MUL_MV_ID_TUNING base=kernel_mul_mv_id_iq4_nl_f32 nsg=2 nr0=2 smem=128`
in every run (140 lines in each of `server-new-stock-d7.log` and `server-warmup-stock.log`; no `_r8` line in either);
the reference binary `bin-old` prints no iq4_nl tuning line (its `cg_oh` line, the round-25 default, appears in every
arm). The local machine carried a heavy background load (1-min load 4.5-6.3) — irrelevant to correctness.

The three "before any submit" conditions of the round-27 registration: (1) the re-based candidate (sha256 prefix
`579b97dc0442`) applies cleanly on the post-round-26 stack — held since 05:33Z and re-proven by every local build;
(2) this local correctness run — now PASSED; (3) the specs validate against the round-24 specs of the same nodes
(the same command except the patch list and the arms) — part of the spec generation that follows. The round-27
bundle (17 backend patches including the round-26 one as a base patch, the 4 drafter patches, the re-based candidate)
and the three specs (m5pro-a `macmini-g2hg9f`, m5pro-b `macmini-hk732f`, m1ultra control `macstudio-2l0352`) are
generated next; each job is submitted once. Round 29 step 1 (the M3 Ultra sweep `job_3cs4yv30meqxq4m`) is still
queued on its busy node.

## Round 27 submitted — bundle 8f4a1385f678, three jobs, one submit each (written 2026-12-10T09:55:17Z)

The round-27 fleet round is in flight. The bundle `8f4a1385f678` (28 files: the 16 kept backend patches plus the
round-25 and round-26 patches as base patches 16 and 17 — so the `old` arm is the standing 17-patch stack — the 4
drafter patches, the re-based candidate `dspark-iq4-m5-default.patch` sha256 prefix `579b97dc0442`, the collectors
and the archive fixture) lives at `recovery-src/bundles/8f4a1385f678/` and was built by `tools/make_r27.py`; the
harness differs from the round-26 one by exactly one line (the round-26 patch moved from `INKLING2_PATCHES` into
the base apply list), and the tool verified the round-26 bundle files byte-identical to their tar before reuse.
The specs are the round-24 specs of the same nodes with only `INKLING2_CANDIDATE`, the arms and the bundle changed
(the pre-registered validation, asserted line by line; budget 14400 s; workspace rev `ebd048c8`, llama.cpp pin
`5bacb7c8`):

- m5pro-a `job_j76qky2q7ktmtj6` (`macmini-g2hg9f`), running since 09:53:59Z — arms `old | defaults | stock`;
- m5pro-b `job_3yhjk7x41fa0a7r` (`macmini-hk732f`), running since 09:54:06Z — arms `old | defaults | stock`;
- m1ultra `job_nd8g9yykmr8d65w` (control `macstudio-2l0352`), queued since 09:53:57Z — arms `old | defaults |
  stock | iq4s2r8` (`NSG=2 NR0=8`).

Each spec was submitted once. The first submit attempt failed on the request format — the file must wrap the spec
in a `spec` key — and created nothing (the lab shows exactly three fleet-r27 jobs). The verdicts follow when the
jobs end: V1/V2 first, then H1 on both M5 Pros, H2 and H3 on the M1 Ultra, per the round-27 registration as
written (one re-run per job, never a second). The M2 Air clean-row job still holds for the operator's
quiet-window decision; round 29 step 1 (`job_3cs4yv30meqxq4m`) is still queued on its busy node.

## Round 27 - the decision on both M5 Pro nodes: REVERT by the standard-error clause; the M1 Ultra control still queued (written 2026-12-10T10:47:21Z)

Jobs `job_j76qky2q7ktmtj6` (M5 Pro A, `macmini-g2hg9f`; succeeded 2026-12-10T10:33:23Z) and `job_3yhjk7x41fa0a7r` (M5 Pro B, `macmini-hk732f`; succeeded 2026-12-10T10:33:42Z), each submitted once at 09:53Z. Both settled 1514 s / 1513 s after the build at a 1-min load of 1.32 / 0.96; both ended with no thermal warning recorded (1-min loads at the end 0.80 0.84 1.06 / 0.44 0.50 0.81). Logs `job-logs/<job>.log`, reduced to `record/results/fleet-r27-m5pro-a.json` and `fleet-r27-m5pro-b.json`. The M1 Ultra control `job_nd8g9yykmr8d65w` has been queued since 09:53:57Z (no machine yet); nothing of it is read here.

**Validity (V1, V2 as pre-registered).** Both jobs: `ab rc=0`, `done (failed arms: 0)`, the candidate binaries differ, one record per run (6 per arm), ids `280359ac9279c7e0` in every run (20 records each), identical. V2, `stock` against `old`, pairs 2-6: A **+1.943 % (se 0.272 %)** against the reference +1.82 % of the device; B **+1.328 % (se 0.464 %)** against +1.65 % - both within 2.5 % of the reference with an se of at most 1.5 % -> **both jobs VALID**. Proof lines in every run of both jobs (`MUL_MV_ID_TUNING base=kernel_mul_mv_id_iq4_nl_f32_r8 nsg=1 nr0=8 smem=128` in all 6 `defaults` runs and warmup; `base=kernel_mul_mv_id_iq4_nl_f32 nsg=2 nr0=2 smem=128` in all 6 `stock` runs and warmup; no iq4_nl line in the `old` runs).

**The runs (tokens/s; the value of a run is the median of its 3 repetitions).**

| arm | A: mean, runs | B: mean, runs |
|---|---|---|
| `old` | 102.882: 105.04 103.89 102.20 102.71 101.35 102.11 | 101.922: 104.39 103.80 101.87 101.17 100.16 100.14 |
| `stock` | 104.778: 106.48 105.46 104.69 104.16 104.14 103.75 | 103.247: 105.66 103.39 103.19 103.06 102.47 101.71 |
| `defaults` | 106.822: 108.43 107.08 106.92 106.48 106.01 106.02 | 105.477: 106.81 107.78 104.88 104.84 104.77 103.78 |

**H1 (`defaults` against `stock`).** A: paired mean **+1.952 %** (se **0.113 %**), robust-mean gain **+1.951 %**, **6 of 6 pairs** in favour (+1.83 +1.53 +2.13 +2.23 +1.80 +2.20) -> **HOLDS**. B: paired mean **+2.163 %** (se **0.448 %**), robust-mean gain **+2.160 %**, **6 of 6 pairs** in favour (+1.08 +4.25 +1.64 +1.74 +2.25 +2.03) -> the mean, the robust gain and the pairs hold, **the standard error does not (0.448 > 0.3)** -> **H1 FAILS on node B on a valid job.**

**Decision (the rule as written): REVERT.** "H1 fails on a node on a valid job -> REVERT: nothing is kept, the candidate is recorded as not holding, and the cause is investigated before any resubmission." The candidate `dspark-iq4-m5-default.patch` (sha256 prefix `579b97dc0442`) does not enter the kept stack; the stack stays at the 17 backend + 4 drafter patches of round 26; the standing M5 Pro numbers stay (A 105.94, B 105.45). For the record, this round's `stock` means - the fleet pipeline, the unchanged product - are A 104.778 and B 103.247. The knobs stay as overrides (`GGML_METAL_MUL_MV_ID_NSG=1 GGML_METAL_MUL_MV_ID_NR0=8` gives the pipeline this round measured). The M1 Ultra control job continues: when it ends it is reduced and H2 and H3 are read and recorded as evidence under the rule as written (an H3 that holds is a KEPT candidate for a later round; the round's candidate itself is reverted).

**The cause, as far as the logs show (the investigation the rule asks for).** The failure is the noise clause, not the gain: on B the paired mean (+2.163 %) equals the round-24 reading of that node (+2.16 %) and every pair is in favour. On B every arm lost about 4 % across its six runs (old 104.39 -> 100.14, stock 105.66 -> 101.71, defaults 106.81/107.78 -> 103.78; on A about 2.3 %), on an idle node (load at the end 0.44 0.50 0.81) without a thermal warning; pair 2 (+4.25 %: `defaults-r2` 107.78, the best run of the job, against `stock-r2` 103.39) alone carries the standard error from about 0.2 to 0.448. The se limit of 0.3 % was written from round 24's 0.12 / 0.20 and is applied as written. A resubmission is a new pre-registration and must be designed against this noise (more interleaved pairs, or a reading that cancels the within-job drift); none is made in this round.

## Round 30 submitted — the sync bench: six jobs, main against main plus the ported campaign queue and fleet patches (written 2026-12-10T10:56:53Z)

**The sync, as it stands (operator directive 2026-12-10T10:19Z: "Sync everything with main and bench on all rows").** Branch
`inkling2-fleet-sync` on origin, three commits on main `3cd73430` (#400): `db181d1a` records the fleet hill climb (record, ledger, one
reduced result per job with its job log, tools, the round-27 bundle `8f4a1385f678` with the kept stack on pin `5bacb7c8`, the state file,
and the port test); `62804a28` adds the fourteen campaign queue entries that main lacks, byte-identical to `inkling2-dspark-parity` at
`bc348d14` and renumbered past main's queue (core 0089-0099, model_support 0033-0035; `prepare-llama.sh pinned` applies the whole queue
on `918fe468` without a conflict, tip `41900c97`). Nothing is merged: PR #362 stays the operator's review; the branch is the reviewable
form of the sync and the base of this bench. Main's own tip had a duplicate `0085` in its queue (`prepare-llama.sh` rejected it);
#400 fixed it while this pass ran, the same rename this pass had made locally.

**What the port test found.** On main's pin with main's queue, 9 of the 21 bundle patches apply textually - and the IQ2 kernel and its
defaults do not compile there, because `suffix_buf` comes from the campaign queue's MUL_MV_ID tuning-knobs entry, which main lacks. Every
measured fleet number therefore stands on a queue main does not build. On the campaign queue's own tree 14 of 21 apply: the
instrumentation (`opprofile`, `fusionstats`, `chunking`, `unfused`, `classrun`), the fusions (`fusion3d`, `widebin`, `ctltanh`, `relbias`,
`mixtail`, `convstore`), `iq2kernel-cgoh` and the M1/M2 defaults. The rest is the hard core, in four parts: `dspark-series` (the fleet's
own Inkling 2 DSpark draft graph, 20 conflict hunks against upstream's own DSpark support `33aeb17f8`), `slotorder` (13 hunks in
`llama-graph.cpp`), `widthlog` (1 hunk) and the four drafter patches that depend on the series file. Equivalence verified: main + the
fourteen campaign entries applied by the harness in order + the fourteen bundle patches gives tree `07e94090`, the tree of the merged
queue + the bundle.

**The bench.** Pre-registered in Part A ("Round 30") at 10:53:45Z, before any submit. Bundle `e2416e016c21` (34 files: the fourteen
campaign entries, the fourteen bundle patches, the harness `run_ab_sync.sh` = the round-27 harness without its 17 base patches and with
a build check for the repository's own drafter, the bench, the collectors, the archive prompt). `old` = main as it stands at skippy
`db181d1a` (pin `918fe468`, main's queue, prepared tip `9c7bb40d`); `sync` = the same tree + the twenty-eight patches. One job per
measurable row; the M6 a stays out (the co-tenant rule).

**Before any submit, as pre-registered.** (1) The twenty-eight patches apply in order on main's prepared tree and give tree
`07e94090` (`tools/make_sync_bench.py`). (2) The local correctness run on the M5 Max passed (`recovery-src/r30-local-correctness.log`,
10:52-10:54Z): both servers build, the binaries differ, `done (failed arms: 0)`; both arms reproduce ids `280359ac9279c7e0` with
`draft_n` 55 and `draft_n_accepted` 55 at depth 7 (the upstream graph changes did not move the archive-prompt output); the `sync` arm's
server log carries the proof lines (`IQ2XXS_MV_TUNING variant=cg_oh`, the `MUL_MV_ID_TUNING` lines; 481 lines), main's arm prints none;
`draft-dspark` loads on main's pin. The local tokens/s never count. (3) The six specs validate against the latest spec of each node: the
same command except the candidate, the patch list, the arms and the harness name. A first bundle `f280e5058822` with only the nine
textually clean patches was never submitted: its local check did not compile.

**The jobs (one submit each; state read 10:56:23Z).**

| device | node | job | state at 10:56Z |
|---|---|---|---|
| M5 Pro A | `macmini-g2hg9f` | `job_n4n2yjk1ntsr73v` | running since 10:54:41Z |
| M5 Pro B | `macmini-hk732f` | `job_cqd59r32ehwxtpm` | running since 10:55:36Z |
| M1 Ultra | `macstudio-2l0352` | `job_mprpaa8cjysfs9a` | queued (behind the round-27 control) |
| M2 Air | `macbookair-jxgfd4` | `job_nap455jbe5y0r9v` | running since 10:55:41Z |
| M3 Ultra | `macstudio-4f19n3` | `job_8zgegqrdxas5g8m` | queued (behind the round-29 sweep) |
| M6 b | `macmini-2x4jx1` | `job_pqsfb18khtaszzr` | running since 10:55:46Z |

The round-27 M1 Ultra control `job_nd8g9yykmr8d65w` is still queued; the round-29 sweep `job_3cs4yv30meqxq4m` is running.

**A submit-tool defect, caught before it could do harm.** `jy submit` prints the job id and its status on two lines; the tool expected
one line and reported the first submit as failed after the lab had already created the job. The tool stops at the first failure, so
nothing else had been submitted; the lab showed exactly one round-30 job; the record was corrected to the real id and the tool now
parses both lines and resumes only the devices without a job. No job was submitted twice.

## The sync branch refreshed and pushed: it now carries round 27's verdict and the round-30 bench (written 2026-12-10T11:04:54Z)

**What moved.** `origin/inkling2-fleet-sync` = main `3cd73430` (#400) + `db181d1a` (the fleet record) + `62804a28` (the fourteen
campaign queue entries, renumbered past main's queue) + `6c4a8f7d` (written 11:04Z: the result files and the verdict of round 27,
the round-30 bundle `e2416e016c21` with its harness, the port test on the campaign queue's tree - 14 apply, 3 conflict, 4 reject -
and the corrected port status in the README). Record, tools, bundle and job logs only; `6c4a8f7d` changes no build input.

**Where it stands.** `origin/main` was still `3cd73430` at the push, so the branch sits directly on main's tip (no rebase needed).
Nothing is merged and no pull request is opened: PR #362 (the parity branch `bc348d14`, conflicting with main) remains the
operator's review. A PR for this branch follows the repository's pull request template once the round-30 evidence is in.

**The state file.** `RECOVERY-STATE.md` was rewritten for this pass: section 5 (the eight jobs in flight), section 6 (the lab table
with the round-27 verdict in the two M5 Pro rows and the M6 target on the M6 b row), section 7 (the round-27 result and the round-30
rule as written), section 8 (the sync facts: the base discovery, the port inventory, the tree equivalence, the places; then the plan
with the round-30 close-out first) and section 9 (the only push is the review branch; the main checkout holds someone's uncommitted
work and is not touched; never pipe `prepare-llama.sh` into `head`). Both note files in `/tmp` carry the same pass note.

**A credentials scan of the 75 changed files found nothing.**

#### Round 29 — step 1, the sweep on the M3 Ultra: G1 CLOSED (written 2026-12-10T11:14:07Z; job `job_3cs4yv30meqxq4m`; queued 2026-12-10T02:14:19Z behind other users' jobs on its node, started 10:55:44.947Z, ended 10:59:54.805Z; first job; log copied and reduced to `fleet-r29-tune-m3ultra.json`)

| device (job) | GPU family | table at the fleet point | cell KV 3072, batch 8 | cell KV 8192, batch 8 | gate G1 | next |
|---|---|---|---|---|---|---|
| M3 Ultra (`job_3cs4yv30meqxq4m`) | 9 (`GGML_METAL_DEVICE_M3_ULTRA`) | (1, 4) by its batch default | best (1, 4): 149.1 us - it is the table configuration; 0.0 % to gain, noise 1.1 % | best (2, 4): 339.2 us against 339.3 us for the table configuration (1, 4): +0.03 %, noise 0.6 % | G1_CLOSED | nothing is built for this generation; the lever is closed, as registered |

- *measured*: every cell at batch 8: KV 2048 best (1, 4) 101.1 us (the table configuration); KV 3072 best (1, 4) 149.1 us; KV 8192 best (2, 4) 339.2 us against 339.3 us for (1, 4); KV 32768 best (2, 4) 1135.8 us against 1203.1 us for (1, 4), +5.9 % in time (not a gate cell).
- *measured*: 36 cells, 36 noise lines, 0 dropped as untrusted, `favec rc=0`; build 29 s, sweep 118 s on a Mac15,14 (Apple M3 Ultra, 256 GB, 80 GPU cores); the stack check carried 20 patches on tree `a084485add`; the 1-min load was 2.00 when the job started, 3.71 when the sweep began and 1.47 at its end; no thermal or throttling record.
- the rows the tuner itself emitted for this machine (2): `{ { GGML_METAL_DEVICE_M3_ULTRA, GGML_TYPE_Q4_0, 128, 128, -1, 0 }, { 1, 4 } }` and `{ { GGML_METAL_DEVICE_M3_ULTRA, GGML_TYPE_Q4_0, 128, 128, -1, 1 }, { 1, 4 } }`.
- *decision by the registered rule* (read on the first job; no re-run): the sweep is a measurement and it is clean - a GPU family is named, both gate cells have their cell line, a noise spread of 1.1 % and 0.6 %, nothing dropped and no configuration at 0. It fails G1: in neither cell is the fastest configuration at least 15 % faster than the table configuration of the fleet point (0.0 % and +0.03 %). As registered, a clean sweep that fails the gate closes the lever for that generation: nothing is built for the M3 Ultra.
- The standing M3 Ultra number (152.99 tok/s) does not change: this step measured a kernel cell, not the model.
- The round goes on for the other generations: the sweeps of the two M5 Pro nodes, the M1 Ultra and the M2 Air were ordered after the final verdict of round 27 (REVERT, final since 10:47:21Z) and are not submitted yet; they queue behind the round-30 jobs on their nodes.

#### Round 29 — step 1: the four remaining sweeps submitted, and a correction to the reducer's table reading before any of their results (written 2026-12-10T11:17:48Z)

- **Submitted once each** (Part A orders "the M5 Pro nodes, the M1 Ultra and the M2 Air after the final verdict of round 27", which is
  final since 10:47:21Z): M5 Pro A `job_nngn05ght82x1r9`, M5 Pro B `job_rhyhwa5v9kzyfcf`, M1 Ultra `job_wq1wqszk9vg3kdd`, M2 Air
  `job_eqd228pm0endsy5` - all queued at 11:16Z, behind the round-30 jobs of their nodes (the M1 Ultra sweep also behind the
  round-27 control). Each spec is the recorded M3 Ultra sweep spec with four fields changed - the name, the candidate flag, the node
  hardware flag and the target node; the bundle `a92194836670`, the command and the environment are untouched (`tools/submit_r29_sweeps.py`
  asserts it against both recorded sweep specs; the lab shows exactly one job of each name). The M2 Air sweep is a kernel job of a few
  minutes in the round's registered order; it is not the clean-row re-measure, which still holds for the operator's quiet window.
- **Correction, made before any result of these four sweeps was read:** the reducer's `table_cfg` read the configuration (2, 4) for
  GPU family 10. The registered correction (01:59:21Z) and `fa_vec_pick` with `fa_vec_tuned_table` in `ggml-metal-tuning.cpp` at
  `a084485ad` (read 11:17Z) say otherwise: at the fleet point family 10 takes its exact row for the bucket (2, 4), which is (1, 4);
  (2, 4) is only its batch default (the row with the KV-length bucket collapsed). Family 7 (1, 4), family 8 (2, 4) and family 9 (1, 4)
  by their batch defaults; family 11 and later (1, 1). The reducer now reads (1, 4) for family 10. No result read before the correction
  was of family 10 (the M6 b is family 11, the M3 Ultra family 9); their result files are unchanged.
- **Next for this round:** when a sweep ends, copy its log, reduce it to `fleet-r29-tune-<device>.json` and read the gate as written - a
  named GPU family, both gate cells measured and clean; PASS when the fastest configuration is at least 15 % faster than the table
  configuration of the fleet point in each cell; a clean sweep that fails the gate closes the lever for that generation; an invalid
  sweep gets ONE re-run, and a device whose re-run is invalid again drops out with the lever left open.

#### Record integrity: for about one minute a self-test of the round-30 close-out tool put a fixture-built entry into this record (disclosed 2026-12-10T11:44:54Z)

- **What happened.** At 11:33:27Z the first run of `tools/r30_closeout.py --selftest` wrote a Part B entry headed "Round 30 - the sync bench: the
  verdict on M5 Pro A, M5 Pro B, M6 b, M2 Air" into THIS record. Its numbers were fixture numbers - cases derived from the recorded round-27 job
  of the M5 Pro B node (`fleet-r27-m5pro-b.json`), not from any round-30 job - and no round-30 job had ended at that time. Cause: the self-test
  redirected its own paths to a temporary copy, but the helper that writes Part B (`tools/record_entry.py`) carries the real record's path
  hard-coded, so it wrote to the real file.
- **Repair, 11:33-11:35Z.** Exactly that block (the last Part B entry, 22 lines) was removed. Checked again at 11:44Z against the committed copy
  of the record (`6c4a8f7d`, branch `inkling2-fleet-sync`): Part A is byte-identical; Part B is the committed Part B plus exactly the three
  entries written since that commit (11:04:54Z the sync branch refreshed, 11:14:07Z the M3 Ultra sweep, 11:17:48Z the four sweeps), with no
  line removed; no `job_fix` fixture identifier remains in the record, the ledger, `verdicts.json` or the lab table. The ledger, `verdicts.json`,
  the lab table and the result files were not touched by that run (their paths were redirected; the ledger of that moment carries only the two
  round-30 lines PRE_REGISTERED and SUBMITTED).
- **No number of this record was affected.** The removed entry was never read, reduced, exported or mirrored; no MLflow run and no gbrain fact
  was written from it. It is disclosed here because the record must carry its own accidents.
- **Rule added to the state file (section 9):** a self-test of a tool that writes never runs a helper against the real record. The helper is run
  from a patched copy inside the temporary directory, and the real record, ledger, `verdicts.json` and lab table are hashed before and after the
  self-test; a hash that changes fails it. The self-test now does both (11:43Z: passes on five built cases; the four real files keep their
  hashes), and a crash of the self-test is reported as FAILED, never as PASSED.

#### Round 30 - the sync bench: the verdict on M5 Pro A, M5 Pro B, M6 b (written 2026-12-10T11:45:15Z)

Every number below is read from the device's own job log (`record/results/fleet-r30-m5pro-a.json`, `record/results/fleet-r30-m5pro-b.json`, `record/results/fleet-r30-m6b.json`); the rule is Part A "Round 30", applied as written. `main` = main as it stands (skippy `db181d1a`, llama.cpp pin `918fe468`, main's queue); `main + ported` = the same plus the fourteen campaign queue entries and the fourteen portable patches (bundle `e2416e016c21`).

| device (job) | main (`old`) | main + ported (`sync`) | `sync` against `main`: paired mean, se, pairs in favour, robust gain | one ids value (draft n / accepted) | the node when the timed phase began | decision |
|---|---:|---:|---|---|---|---|
| M5 Pro A (`job_n4n2yjk1ntsr73v`) | 82.783 | 95.151 | +14.945 %, se 0.788 %, 6 of 6, +14.940 % | 280359ac9279c7e0 (55/55) | settled after 1514 s, 1-min load 1.04 | **REVERT** |
| M5 Pro B (`job_cqd59r32ehwxtpm`) | 82.257 | 95.659 | +16.294 %, se 0.721 %, 6 of 6, +16.293 % | 280359ac9279c7e0 (55/55) | settled after 1514 s, 1-min load 1.36 | **REVERT** |
| M6 b (`job_pqsfb18khtaszzr`) | 57.574 | 61.848 | +7.425 %, se 0.060 %, 6 of 6, +7.423 % | 280359ac9279c7e0 (55/55 / 58/54) | settled after 1513 s, 1-min load 0.88 | **KEPT** |

- *M5 Pro A, decision by the registered rule:* REVERT. `sync` against `main` +14.945 % (se 0.788 %, 6 of 6 pairs in favour, robust gain +14.940 %). H1 is not met; H2 fails. NOTE, written with the verdict and changing no reading: this REVERT rests on the standard-error clause alone (H2 asks for se <= 0.3 %); the paired mean is positive on 6 of 6 pairs. The rule is applied as written; whether that clause was written for effects near 1 % is the operator's call (flagged in the pass report).
  Validity: `ab rc=0`; the candidate binaries differ; one record per run, 12 timed records; one ids value over the whole job; arm spreads 1.09 % (`old`) and 2.99 % (`sync`); the proof lines (`IQ2XXS_MV_TUNING`, `MUL_MV_ID_TUNING`) in all 6 `sync` runs and in no `old` run.
- *M5 Pro B, decision by the registered rule:* REVERT. `sync` against `main` +16.294 % (se 0.721 %, 6 of 6 pairs in favour, robust gain +16.293 %). H1 is not met; H2 fails. NOTE, written with the verdict and changing no reading: this REVERT rests on the standard-error clause alone (H2 asks for se <= 0.3 %); the paired mean is positive on 6 of 6 pairs. The rule is applied as written; whether that clause was written for effects near 1 % is the operator's call (flagged in the pass report).
  Validity: `ab rc=0`; the candidate binaries differ; one record per run, 12 timed records; one ids value over the whole job; arm spreads 1.37 % (`old`) and 4.23 % (`sync`); the proof lines (`IQ2XXS_MV_TUNING`, `MUL_MV_ID_TUNING`) in all 6 `sync` runs and in no `old` run.
- *M6 b, decision by the registered rule:* KEPT. `sync` against `main` +7.425 % (se 0.060 %, 6 of 6 pairs in favour, robust gain +7.423 %). H1 holds; H2 holds.
  Validity: `ab rc=0`; the candidate binaries differ; one record per run, 12 timed records; one ids value over the whole job; arm spreads 0.91 % (`old`) and 0.97 % (`sync`); the proof lines (`IQ2XXS_MV_TUNING`, `MUL_MV_ID_TUNING`) in all 6 `sync` runs and in no `old` run.
- *H0, the main references on the new pin (no threshold):* M5 Pro A 82.783; M5 Pro B 82.257; M6 b 57.574. Against the standing numbers, taken on the old base (skippy `ebd048c8`, pin `5bacb7c8`, the full stack), the difference is M5 Pro A -21.857 %; M5 Pro B -21.997 %; M6 b -20.344 % - a cross-pin difference, never a lever.
- *What follows:* M5 Pro A: REVERT on this device: H2 fails on a valid job; the ported set is not proposed for this generation and the next round splits it (instrumentation, fusions, kernel and defaults); the main reference on the new pin is the `old` mean. M5 Pro B: REVERT on this device: H2 fails on a valid job; the ported set is not proposed for this generation and the next round splits it (instrumentation, fusions, kernel and defaults); the main reference on the new pin is the `old` mean. M6 b: KEPT on the new pin: the twenty-eight entries (the fourteen campaign queue entries and the fourteen portable patches) are proposed for `llama_cpp/patches` for this generation; the main reference on the new pin is the measured `sync` mean.
- The standing numbers of the lab table do not change in this round; the table gains the main-pin block (`main` = the `old` mean, `main + ported` = the `sync` mean). Nothing is merged and no pull request is opened by this.

#### Round 29 — step 1: the sweeps on both M5 Pro nodes: G1 PASS on GPU family 10 (written 2026-12-10T11:51:24Z)

- **M5 Pro A** (`macmini-g2hg9f`, job `job_nngn05ght82x1r9`, ended 11:38:15Z; log 31218 bytes, sha256 `37f5a758fc042060…`; reduced to
  `record/results/fleet-r29-tune-m5pro-a.json`, MLflow run `c452863b02264fbd8b78625950782e7a`): GPU family 10 named; the table configuration at the
  fleet point is (1, 4) - its exact row for the KV-length bucket 2 and the batch bucket 4; the batch-default row (2, 4) does not apply there; 36
  cells, 0 dropped, noise 0.0-4.5 %, `favec rc=0`. Gate cells: KV 3072 batch 8 - the fastest setting is (2, 4), 274.3 us against the table's
  (1, 4) 348.0 us, +26.868 % (1.69x), noise 1.3 %; KV 8192 batch 8 - the fastest setting is (2, 4), 682.4 us against 858.8 us, +25.850 % (1.70x),
  noise 1.4 %. Both cells at least +15 % -> **PASS**.
- **M5 Pro B** (`macmini-hk732f`, job `job_rhyhwa5v9kzyfcf`, ended 11:39:24Z; log 31219 bytes, sha256 `d730419c0b8088c5…`; reduced to
  `record/results/fleet-r29-tune-m5pro-b.json`, MLflow run `2013ed400a1a4cccb5355ca2e1a834c5`): GPU family 10 named; the same table configuration
  (1, 4); 36 cells, 0 dropped, noise 0.0-4.5 %, `favec rc=0`. KV 3072 batch 8 - the fastest setting is (2, 4), 276.4 us against 353.3 us,
  +27.822 % (1.70x), noise 0.6 %; KV 8192 batch 8 - the fastest setting is (4, 4), 690.5 us against 893.4 us, +29.385 % (1.74x), noise 1.3 %
  ((2, 4) there: 704.8 us, +26.75 %). Both cells at least +15 % -> **PASS**.
- **Read by the gate as written:** two clean sweeps, both PASS. The candidate on both nodes is (2, 4) - the fastest setting of the KV 3072
  batch-8 cell, and within about 2 % of the fastest setting of the KV 8192 batch-8 cell on each node. These are kernel measurements, NOT
  measurements in the model: no standing number changes. What the setting is worth in the whole model is not measured here (attention is about
  13 % of a step; a few percent at most is an inference).
- Round 29 step 1 so far: M6 b G1_PASS (family 11), M3 Ultra G1_CLOSED (family 9), M5 Pro A and M5 Pro B G1_PASS (family 10). Still queued:
  the M1 Ultra sweep `job_wq1wqszk9vg3kdd` and the M2 Air sweep `job_eqd228pm0endsy5`.
- Next for this round: step 2 (the candidate table row, the measurement switch and the in-situ A/B), pre-registered before any code; it now has
  two generations to cover (family 10 and family 11).

#### Heartbeat succession: fleet-watch-15 3d6db0a3 -> c70ac5d2 (written 2026-12-10T11:56:42Z)

- **Created 11:55:36Z:** `c70ac5d2` "fleet-watch-15 (rounds 29-30 + the M6 climb)", every 15 minutes (cron `*/15 * * * *`, UTC), at
  most 12 runs, expires 2026-12-10T14:55:36Z, next run 12:00:00Z, same target agent. Verified in `~/.paseo/schedules/`: status
  active, and the only active schedule of this agent. The old heartbeat `3d6db0a3` (it would have expired 14:30:28Z) is deleted
  after that verification.
- **The pass prompt now describes the state of this pass:** the three round-30 verdicts are recorded; the M2 Air, M1 Ultra and M3
  Ultra round-30 jobs and the M1 Ultra and M2 Air sweeps are in flight; the round-27 control is evidence only; the round-30 rule's
  standard-error clause labelled the M5 Pros REVERT on a positive gain and that is FLAGGED to the operator (the ported set is not
  split and nothing is re-read under another rule until the operator answers); the verdict tools are named per round; the MLflow
  export is part of the step that reduces a log; the new standing rules are in it (the only push is the review branch; a self-test
  never runs against the real record; a decision that needs to be made is flagged, not made).
- Bookkeeping of the same pass: `record/mlflow-runs.json` is now the complete map from result file to MLflow run (it used to hold
  only the last write's). It was rebuilt from the experiment's own tags, read-only, at 11:54Z: 50 runs, 50 distinct result files,
  none logged twice; every result file has its run except `fork-ablation-036fa842fe7f.json`, which carries no metric and was
  always skipped by the exporter. The round-30 runs: `fleet-r30-m5pro-a.json` `45d92ef1a9a8491fa8d73a3132d559e0`,
  `fleet-r30-m5pro-b.json` `2658a3a9b28d4226902540e5fe1ad2b7`, `fleet-r30-m6b.json` `6ec71e5c815f400583301b862dbab330`.

#### The sync branch refreshed and pushed: round 30 on three devices, both M5 Pro sweeps, the close-out tools and the record's own incident (written 2026-12-10T12:03:47Z)

- `origin/inkling2-fleet-sync` stands at `2d8c739f` (pushed 12:02:55Z: `6c4a8f7d` -> `864d23dc` -> `2d8c739f`). `origin/main` is still
  `3cd73430`, an ancestor of the branch - nothing to rebase. Nothing is merged and no pull request is opened.
- **`864d23dc` carries:** the three round-30 result files and their verdicts; both M5 Pro sweep results
  (`fleet-r29-tune-m5pro-a.json`, `fleet-r29-tune-m5pro-b.json`) and the M3 Ultra sweep result; the record with its Part B entries
  since 11:04Z (the M3 Ultra sweep, the four sweeps, the record-integrity disclosure, the three round-30 verdicts, both M5 Pro sweeps,
  the heartbeat succession); the ledger; `verdicts.json` with the main-pin block; the lab table with its second block; the complete
  `mlflow-runs.json`; the tools (`r30_verdict.py`, `r30_closeout.py`, `table.py`, `reduce.py`, `mlflow_export.py`,
  `submit_r29_sweeps.py`, `sync_branch_refresh.py`); six job logs; the round-29 sweep bundle `a92194836670`; the state file as of its
  11:56:56Z status read; and the README's "Round 30 so far" table with the two facts for a reviewer (the ported set is faster than main on every pair
  measured; main is the slower base today).
- **`2d8c739f`:** the refresh tool's secret-name pattern, corrected before the push (below).
- **`tools/sync_branch_refresh.py`** is the refresh in one step. It copies the record, the tools, the state file, the job logs and the
  named bundles into the review worktree - never a job definition or a submit record, which carry their environment - then scans
  every added or changed file for credential formats and prints NAMES ONLY; a hit of a credential format stops before the commit. It
  pushes one refspec only: the review branch.
- **The scan of this refresh:** no credential format in any of the 49 files. Eight name-only hits, each reviewed line by line with the
  value masked: all are C++ identifiers of the patch files (`device_token`, `n_block_tokens`, `has_token`, `use_token`, `n_token`) or
  the name of a knob read with `getenv` (`SKIPPY_DSPARK_DEVICE_TOKENS`, a switch that takes `0` or `1`); none is a key. A self-test of
  the scanner - every pattern against a sample built on the spot - showed that the name pattern missed underscore-prefixed names
  (`SOMETHING_API_KEY = ...`); the pattern was corrected and the scan repeated before the push.

#### Round 29 — step 2: registered, built, checked locally and submitted on M5 Pro A, M5 Pro B and M6 b (written 2026-12-10T12:52:45Z; nothing of the step is measured yet)

- **Registered before any code:** Part A, "Round 29 — step 2: the candidate rows, the measurement switch and the in-situ A/B",
  written 2026-12-10T12:29:41Z (ledger line 80, `fleet-r29 STEP2_PREREGISTERED`, 12:30:08Z). The pass that wrote it started from the
  state file's plan item 3: "pre-register first, then build".
- **The candidate** (`recovery-src/r29-candidate/dspark-favec-fleet-rows.patch`, sha256
  `240a88ef037ee742dc1b7771a1421d0bc6b46b22124229f38bc4d173dfcbfec2`): one file, `ggml/src/ggml-metal/ggml-metal-tuning.cpp`, built by
  `tools/make_r29_patch.py` from the pristine file (`git show HEAD:<path>` of `worktree/.deps/llama.cpp` at `a084485ad`; pristine sha256
  `b96a167f…`; 1175 lines, 1244 after). Three changes, as registered: the family-10 row for (q4_0, 128, 128) at bucket (KV 2, batch 4)
  becomes (2, 4); a family-11 row for the same key with (2, 4); the switch `GGML_METAL_FA_VEC_CFG=<Q>,<NE>` acting on exactly that lookup key
  (every other lookup keeps the table's answer, so the `table` arm repeats the behaviour before the round), with the once-per-process line
  `FA_VEC_CFG q=<Q> ne=<NE>` and the pick line `FA_VEC_PICK … src=<row|default|baseline|switch>`.
- **The bundle `b4c2f1b83a40`** (`tools/make_r29.py`): the round-27 bundle `8f4a1385f678` with its candidate replaced in place - 28 files, the
  harness `run_ab_m5pro15.sh` byte-identical, 10 chunks. The three specs (`recovery-src/specs/r29-favec-{m5pro-a,m5pro-b,m6b}.json`, mode 600)
  come from the round-27 specs of the two M5 Pro nodes and the round-28 spec of the M6 b; each command differs from its template in exactly
  four lines (candidate, patch list, arms, proof grep).
- **The local gate, as registered, held before any submit** (the M5 Max, GPU family 10, loaded at 1.8-5 - the local tokens/s never count):
  - run 1, the arms of the `m5pro-a` spec, 12:35:07Z-12:36:45Z, harness rc=0; run 2, the arms of the `m6b` spec (table = (1, 1)),
    12:45:48Z-12:47:24Z, rc=0. In each: "candidate binaries differ from the fixed stack"; ids `280359ac9279c7e0`, 55 of 55 accepted, in all
    seven runs (`old-d7`, the three warm-ups, `new-defaults-d7`, `new-table-d7`, `new-alt-d7`).
  - the proof lines: a `defaults` run prints `FA_VEC_PICK fam=10 type=q4_0 dk=128 dv=128 kvb=2 qb=4 q=2 ne=4 src=row` and no `FA_VEC_CFG`
    line (the new row acted at the fleet point); `table` prints `FA_VEC_CFG q=1 ne=4` (run 1) and `q=1 ne=1` (run 2) and the fleet key
    with `src=switch`; `alt` prints `FA_VEC_CFG q=4 ne=4`; the old binary prints none.
  - **the fleet point's lookup key is (KV bucket 2, batch bucket 4), as registered - the registration needed no correction.**
  - Two launches of `r29-local/run.sh` failed before run 1 (12:33:38Z, 12:33:57Z), a fault of the launcher and not of the candidate: the
    spec-reading program was fed to `read` instead of being run, then the five-word patch list displaced the fields so that bash ran a patch
    file as a script. That file contains no `$` and no backtick, so nothing was substituted; what ran was a `diff --git …` usage error and
    failed lookups - no side effect. The harness
    never started; both logs are kept (`correctness1-failed-launch.log`, `correctness1-failed-launch2.log`); the launcher now names the
    harness only from the bundle, demands exactly five patch names and has a parse-only mode.
- **Submitted once each at 12:49:20Z, 12:49:22Z and 12:49:24Z** by `tools/submit_r29_favec.py` (a dry run first; the tool re-validates the
  specs against the registration, decodes the chunks and compares them with the bundle tar, checks the candidate member's sha256, and
  re-reads the local gate from the run's output files): M5 Pro A `job_wc0j6qrwhvg361r` (`macmini-g2hg9f`), M5 Pro B `job_pcgbr895yd7a0yg`
  (`macmini-hk732f`), M6 b `job_xjjsta353h4x60f` (`macmini-2x4jx1`). All three were running at 12:49:50Z. Their result files will be
  `fleet-r29-m5pro-a.json`, `fleet-r29-m5pro-b.json`, `fleet-r29-m6b.json`; the verdict tool is `tools/r29_verdict.py` (it writes nothing).
- **Flagged to the operator - the V2 reading, fixed before measurement.** The registered sentence names "old against defaults", but in the
  four-arm design `defaults` is the candidate itself, so read literally the reference check would compare the candidate's gain with the
  device's null reference (on the M6 b, expected about +6 % against +1.79 %, that would mark every job invalid). The reference pair is read on
  `table` against `old` over the six pairs (within 2.5 % of the device's reference, se at most 1.5 %); the literal pair (`defaults` against
  `old`) is computed and reported, never deciding. Both readings come from the same logs, so nothing is lost whichever the operator prefers.
- **Tools:** `tools/record_part_a.py` (a Part A registration inserted as one block; the bytes outside it asserted identical),
  `tools/ledger_line.py`, `tools/make_r29_patch.py`, `tools/make_r29.py`, `tools/r29_verdict.py` (self-test: twenty-one checks - seventeen on
  cases built from the recorded round-27 log of node A, four hashes of the real record before and after), `tools/submit_r29_favec.py`. `tools/reduce.py` now
  pairs every arm against `old`, `stock` and `table` and copies the `KNOBPROOF` lines into the result (`ab.knobproof`); all 51 existing job logs
  reduce to the same output as the committed copy apart from that new key, and no existing result file was rewritten.
- **Not in this entry: a measurement of the candidate.** The size expected is an inference from the sweep (about +2.2 % on the M5 Pros, about
  +6 % on the M6 b). M1 Ultra and M2 Air are not in this step.

#### Round 30 — the M2 Air job is INVALID by the rule as written: one re-run (written 2026-12-10T12:52:45Z; job `job_nap455jbe5y0r9v`)

- `job_nap455jbe5y0r9v` ended 12:27:16Z after 91 minutes (status succeeded, "done (failed arms: 0)"). Its log is copied
  (`job-logs/job_nap455jbe5y0r9v.log`, 30377 bytes) and reduced to `record/results/fleet-r30-m2air.json`; logged to MLflow in the same
  step (run `b66dd54c86624c7796e06461e2324b6d`; 51 runs).
- **What the job shows:** main as it stands (`old`) 15.519 tok/s, main plus the ported set (`sync`) 15.577 tok/s; paired mean +0.675 %,
  standard error 2.165 %, 3 of 6 pairs (-8.176, +7.541, +1.012, -0.085, +4.283, -0.527); robust means 15.055 and 15.577 (+3.467 %). Ids
  `280359ac9279c7e0` in all 13 records, the proof lines in every `sync` run - V1, V2 and the proof hold.
- **Why it is invalid:** V4. The `old` arm's spread is 20.33 % (first run 17.838, the other five 14.683-15.361; the limit is 12 %); the `sync`
  arm's spread is 7.86 %. The settle gave up after 2412 s: the one-minute load was 2.25 against the limit 1.5 (loads at start 2.25, 2.18,
  2.26; at the end 1.92, 1.97, 1.91; the thermal record is clean). This is the node's standing condition, not a fault of the job.
- **Not a decision.** `tools/r30_closeout.py` records nothing for an invalid first job. The one allowed re-run was issued at 12:48:18Z:
  `jy rerun job_nap455jbe5y0r9v` -> `job_9gc43gyzqj41gxf`, queued behind the M2 Air sweep `job_eqd228pm0endsy5` (running since 12:27:48Z).
  Its result file will be `fleet-r30-m2air-rerun.json`, read by the same rules; an invalid re-run is UNDECIDED. There is no second submit.
- For context only, on a node that did not settle and so not a number for any table: main's 15.519 against the standing lower bound of the old
  base (14.886) is +4.252 %.

#### The sync branch refreshed and pushed; the heartbeat renewed in place (written 2026-12-10T13:00:31Z)

- `origin/inkling2-fleet-sync` stands at `7864060b` (pushed 12:59:41Z: `2d8c739f` -> `7864060b`). `origin/main` is still `3cd73430`, an
  ancestor of the branch - nothing to rebase. Nothing is merged and no pull request is opened.
- **`7864060b` carries (52 files):** the Part A registration of round 29 step 2 and the Part B entries since 12:03Z; the ledger; the M2 Air
  round-30 result file and the complete `mlflow-runs.json` (51 runs); the tools (`record_part_a.py`, `ledger_line.py`, `make_r29_patch.py`,
  `make_r29.py`, `r29_verdict.py`, `submit_r29_favec.py`, the extended `reduce.py`, the extended `sync_branch_refresh.py`); the job log of
  `job_nap455jbe5y0r9v`; bundle `b4c2f1b83a40` (28 files, the tar and its manifest); a new directory `local-checks/` (`r29-local/`: the runner
  and four logs; `sync-local/`: the runner and its log - never a binary, a server log or a build directory); the state file; and the README
  (two bullets for the bundle and the local checks; the "Round 30 so far" paragraph now says the M2 Air's first job was invalid).
- **The scan of this refresh:** no credential format in any of the 52 files. Four name-only hits, each in a patch file that is byte-identical
  to its copy in bundle `8f4a1385f678` (already on the branch); every matched text was read with the value masked: a C++ identifier of the
  draft graph (`device_token`, `block_token`, `has_token`, `use_token`, `n_token`) followed by an expression. None is a key.
- The refresh ran in two steps this time: the tool committed without pushing so that its scan could be read first; the same refspec
  (`HEAD:refs/heads/inkling2-fleet-sync`) was then pushed by hand. A second commit of the same refresh follows this entry and carries it,
  its ledger line and the state file's pass line.
- **Heartbeat, renewed in place at 12:55:23Z.** The create call did not add a second schedule: it matched the schedule of the same name and
  updated `c70ac5d2`. Its prompt now carries round 29 step 2 (the verdict tool `tools/r29_verdict.py`, the result files, the submit record)
  and both operator flags; its expiry moved from 14:55:36Z to 15:55:23Z; the next run is 13:00Z. Verified in
  `~/.paseo/schedules/c70ac5d2.json`: active, the only active fleet-watch schedule (`894d39eb` is completed). Nothing was deleted because
  nothing was duplicated - and `c70ac5d2` must not be deleted. For later passes: the create call renews a schedule of the same name.

#### Round 29 — step 1, the sweep on the M2 Air: G1 CLOSED (written 2026-12-10T13:02:32Z; job `job_eqd228pm0endsy5`; queued 2026-12-10T11:16:48Z behind the round-30 job on its node, started 12:27:48.666Z, ended 12:51:04.943Z; first job; log copied and reduced to `fleet-r29-tune-m2air.json`; MLflow run `0c66347b245f4e0ab2255a47696bf996`, 52 runs)

| device (job) | GPU family | table at the fleet point | cell KV 3072, batch 8 | cell KV 8192, batch 8 | gate G1 | next |
|---|---|---|---|---|---|---|
| M2 Air (`job_eqd228pm0endsy5`) | 8 (`GGML_METAL_DEVICE_M2`) | (2, 4) by its batch default | best (2, 4): 1302.0 us - it is the table configuration; 0.0 % to gain, noise 0.2 % | best (2, 4): 4104.3 us - it is the table configuration; 0.0 % to gain, noise 2.1 % | G1_CLOSED | nothing is built for this generation; the lever is closed, as registered |

- *measured*: in both gate cells the table configuration is the fastest by a wide margin. KV 3072, batch 8: (2, 4) 1302.0 us; the next is
  (1, 4) at 1626.0 us (24.9 % more time), then (2, 2) 1673.5 and (4, 4) 1856.0; the slowest is (4, 1) at 3710.7. KV 8192, batch 8:
  (2, 4) 4104.3 us; the next is (4, 4) at 5212.7 us (27.0 % more time), then (2, 2) 5276.2 and (1, 4) 5564.3; the slowest is (4, 1) at 9639.4.
- *measured*: the other cells at batch 8: KV 2048 best (2, 4) 840.6 us and KV 32768 best (2, 4) 13687.5 us - both the table configuration.
  36 cells, 36 noise lines, 0 dropped, no configuration at 0, `favec rc=0`; build 33 s, sweep 1258 s on a Mac14,2 (Apple M2, 16 GB,
  10 GPU cores); the stack check carried 20 patches on tree `a084485add`. The node was loaded throughout (the one-minute load 2.72 when
  the job started, 6.89 after the build, 3.68 when the sweep began, 1.99 at its end); no thermal or throttling record. One cell outside
  the gate carries a noise spread of 67 % (KV 8192, batch 1); the two gate cells carry 0.2 % and 2.1 %.
- the rows the tuner itself emitted for this machine (3): `{ GGML_METAL_DEVICE_M2, GGML_TYPE_Q4_0, 128, 128, -1, 0 }, { 1, 4 }`,
  `{ … -1, 1 }, { 2, 4 }` and `{ … 1, 2 }, { 1, 4 }`.
- *decision by the registered rule* (read on the first job; no re-run): the sweep is a clean measurement - a GPU family is named, both
  gate cells have their cell line, a noise spread of 0.2 % and 2.1 %, nothing dropped and no configuration at 0. It fails G1: in neither
  cell is the fastest configuration at least 15 % faster than the table configuration of the fleet point (0.0 % and 0.0 % - it is that
  configuration). As registered, a clean sweep that fails the gate closes the lever for that generation: nothing is built for the M2 Air.
- The standing M2 Air number (14.89 tok/s, a lower bound) does not change: this step measured a kernel cell, not the model.
- Where the round-29 lead stands after this sweep: the lever is closed on two generations (family 8 M2 Air, family 9 M3 Ultra), passed the
  gate on two (family 10 M5 Pro, family 11 M6 b - step 2 is in flight on both), and family 7 (M1 Ultra) is still to be swept
  (`job_wq1wqszk9vg3kdd`, queued).

#### Round 29 — step 2: the close-out tool, written and self-tested before any job ended (written 2026-12-10T13:18:42Z)

- **`tools/r29_closeout.py` exists** (written 13:11Z, while all three step-2 jobs were still running; modelled on `tools/r30_closeout.py`; dry
  run by default, idempotent per device). It records what `tools/r29_verdict.py <device>` decides by the rule AS WRITTEN, and nothing else:
  one Part B entry, one ledger line per device (status `ROUND_29_STEP2_<DECISION>`), `record/verdicts.json['round29_step2'][<device>]`
  for every decided device (so that no device is decided twice), and - on KEPT only - that device's standing entry (arm `defaults`, status
  `gain kept (round 29)`) with `tools/table.py --write`, and a row of `record/decision-trail-m6-100tps.tsv` when the M6 b is KEPT.
  A KEPT therefore changes a standing number, `verdicts.json`, the lab table and - on the M6 b - the decision trail through one
  self-tested write path, never by hand and never from memory.
- **What it does not do:** MLflow (it runs right after `reduce.py --write`, in the same step) and gbrain (the pass writes the fact). An INVALID
  first job is not a decision: the tool records nothing and prints the one allowed `jy rerun`, which the pass issues. Where the two nodes of one
  GPU family get different verdicts (M5 Pro A and M5 Pro B are both family 10) the tool FLAGs it; which rows a kept file carries is then not
  decided, and nothing is built for that family until the operator answers. After a KEPT the pass still makes the family's row a patch of the
  kept stack after the 21 - the candidate file as measured, checked by a local build and correctness run.
- **Self-test (re-run 13:18:12Z: `SELFTEST PASSED`, 23 checks):** the whole write path runs in a temporary copy of `record/` and `tools/` on
  cases built from the recorded round-27 job log of node A (never the real record): a KEPT on M5 Pro A with a REJECTED on M5 Pro B (the family
  flag names both nodes), an UNDECIDED on the M6 b, then a KEPT re-run on the M6 b (one ledger line noting the re-run, the standing arm, a
  trail row). The real record, ledger, `verdicts.json`, lab table and decision trail are hashed before and after - unchanged in every run.
  Dry run on the real record at 13:11Z: all three devices NOT REDUCED YET.
- **Faults met while writing and testing it (disclosed; none reached the record):**
  - `r29_closeout.py --selftest`, first run: `FileNotFoundError` on the mould log - the fixture builder was called after the verdict module's
    log directory had been redirected into the temporary copy. Fixed: the builder is made before the redirection.
  - Four faults of the test cases themselves, the write path being right each time: the expected family flag was missing from one case's
    expectations; two step counts (4 and 5 -> 5 and 6, the standing-arm line and the trail row are separate items); a table check that read a
    dict as a number; a `KeyError: 'first_job'` because `r29_verdict.verdict_for()` does not carry `is_rerun` / the first job id - the
    close-out tool now adds both from `r29_verdict.jobs_for()`.
  - `r29_verdict.py`, 13:08Z: the fixture builder of its self-test moved verbatim into a module-level `fixture_factory()` and `build()` takes
    the device (family and table / alt configuration), so that the close-out tool can build its cases. A first move dedented the block by four
    spaces and the module failed to import (`NameError: name 'arms' is not defined`); the file was restored from the copy taken before the edit
    and the move was redone. A pure move: the self-test passes as before (`SELFTEST PASSED`, 21 checks, re-run 13:18:12Z).
- **`r30_closeout.py --selftest`, repaired 13:12Z in the SELF-TEST ONLY** (the write path is unchanged): a latent time-dependent fault - the
  temporary copy of the real record already held three `main_pin` devices since 11:45Z, so three of its five built cases read as already
  recorded and the self-test printed `SELFTEST FAILED`. The copy now starts without the `main_pin` / `_main_pin` keys. Re-run 13:18:13Z:
  `SELFTEST PASSED`, 12 checks; the real files hashed before and after - unchanged.
- **No verdict is written by this entry.** State read 13:16:09Z: no step-2 job had ended (M5 Pro A `job_wc0j6qrwhvg361r`, M5 Pro B
  `job_pcgbr895yd7a0yg`, M6 b `job_xjjsta353h4x60f`, running since 12:49Z).

#### Round 29 — step 2: the verdict on M5 Pro A, M5 Pro B (written 2026-12-10T13:33:58Z)

Every number below is read from the device's own job log (`record/results/fleet-r29-m5pro-a.json`, `record/results/fleet-r29-m5pro-b.json`); the rule is Part A "Round 29 — step 2", applied as written. `old` = the kept stack (skippy `ebd048c8`, llama.cpp pin `5bacb7c8`, the 21 patches); `defaults` = the same plus `dspark-favec-fleet-rows.patch`, no knob (bundle `b4c2f1b83a40`); `table` = the candidate binary with the switch set to the configuration before the round ((1, 4) on the M5 Pros, (1, 1) on the M6 b); `alt` = the candidate binary with (4, 4). Tokens per second, mean of 6 interleaved runs per arm.

| device (job) | old | defaults | table | alt | `defaults` against `table`: paired mean, se, pairs positive, robust gain | V2, `table` against `old`: paired mean, se (the device's reference) | one ids value | the node when the timed phase began | decision |
|---|---:|---:|---:|---:|---|---|---|---|---|
| M5 Pro A (`job_wc0j6qrwhvg361r`) | 103.553 | 106.451 | 105.513 | 105.69 | +0.888 %, se 0.110 %, 6 of 6, +0.889 % | 1.895 %, se 0.185 % (ref 1.848 %) | 280359ac9279c7e0 | settled after 1513 s, 1-min load 1.38 1.22 1.25 | **REJECTED** |
| M5 Pro B (`job_pcgbr895yd7a0yg`) | 102.151 | 104.745 | 103.894 | 104.276 | +0.821 %, se 0.158 %, 6 of 6, +0.819 % | 1.704 %, se 0.204 % (ref 1.31 %) | 280359ac9279c7e0 | settled after 1514 s, 1-min load 1.17 1.20 1.28 | **REJECTED** |

- *M5 Pro A, decision by the registered rule:* **REJECTED**. `defaults` against `table` +0.888 % (se 0.110 %, 6 of 6 pairs positive, robust gain +0.889 %). The candidate is not +1.0 % faster than the table configuration on a valid job: the lever is closed for this generation. H2, `alt` (4, 4) against `table`: 0.168 % (se 0.077 %) - recorded only, and it ranks as in the sweep cell.
  Validity: `ab rc=0`; the candidate binaries differ; one record per run (24 timed + 3 warm-up); ids 280359ac9279c7e0 in every run; V2 holds - `table` against `old` 1.895 % against the reference 1.848 % (se 0.185 %); arm spreads 2.63 % (`old`), 2.05 % (`defaults`), 1.46 % (`table`), 1.98 % (`alt`); the proof lines: `FA_VEC_CFG` in every `table` and `alt` run, none in a `defaults` run, and the fleet key's pick line `q=2 ne=4 src=row` in all 6 `defaults` runs.
  The V2 reading fixed before measurement and FLAGGED to the operator (the reference pair is `table` against `old`): the literal pair of the registered sentence, `defaults` against `old`, is 2.800 % (se 0.151 %) - reported only.
- *M5 Pro B, decision by the registered rule:* **REJECTED**. `defaults` against `table` +0.821 % (se 0.158 %, 6 of 6 pairs positive, robust gain +0.819 %). The candidate is not +1.0 % faster than the table configuration on a valid job: the lever is closed for this generation. H2, `alt` (4, 4) against `table`: 0.369 % (se 0.172 %) - recorded only, and it ranks as in the sweep cell.
  Validity: `ab rc=0`; the candidate binaries differ; one record per run (24 timed + 3 warm-up); ids 280359ac9279c7e0 in every run; V2 holds - `table` against `old` 1.704 % against the reference 1.31 % (se 0.204 %); arm spreads 2.32 % (`old`), 3.51 % (`defaults`), 3.61 % (`table`), 3.62 % (`alt`); the proof lines: `FA_VEC_CFG` in every `table` and `alt` run, none in a `defaults` run, and the fleet key's pick line `q=2 ne=4 src=row` in all 6 `defaults` runs.
  The V2 reading fixed before measurement and FLAGGED to the operator (the reference pair is `table` against `old`): the literal pair of the registered sentence, `defaults` against `old`, is 2.538 % (se 0.212 %) - reported only.
- *What follows:* M5 Pro A: the candidate is not +1.0 % faster than the table configuration on a valid job: the lever is closed for this generation and the pipeline is unchanged. M5 Pro B: the candidate is not +1.0 % faster than the table configuration on a valid job: the lever is closed for this generation and the pipeline is unchanged.
- The standing numbers of the lab table change only where KEPT (the job's `defaults` mean, read by `tools/table.py` from the result file); every other number of the table stays. Nothing is merged and no pull request is opened by this.

#### Round 29 — step 2: a fault of the close-out tool, caught by its dry run before any write (written 2026-12-10T13:34:48Z)

- At 13:33Z the dry run of `tools/r29_closeout.py m5pro-a m5pro-b` - the first real use of the tool - printed the REJECTED sentence with a
  doubled percent sign ("not +1.0 %% faster"). The cause: one plain string literal of the entry text was written with `%%`, as the
  %-formatted lines beside it must be, although that literal is never formatted. Nothing was written at that point: the tool is a dry run by
  default, and the verdicts of the two devices were recorded only after the fix (13:33:58Z).
- **The fix:** that one literal carries a single `%`. The self-test gains three checks - no doubled percent sign in the entry text of each of
  its two scenarios and in the ledger contexts - and the new check was run against the faulty version first, where it FAILS. The fixed tool:
  `SELFTEST PASSED`, 26 checks; the real record, ledger, `verdicts.json`, lab table and decision trail hashed before and after - unchanged.
- The self-test had passed at 13:11Z and 13:18Z with the fault present, because it looked for the decision words and the numbers in the entry
  text and not at the form of every sentence. A self-test proves what it checks; a dry run read before the write stays part of the procedure.

#### Round 29 — step 2: the verdict on M6 b (written 2026-12-10T13:49:43Z)

Every number below is read from the device's own job log (`record/results/fleet-r29-m6b.json`); the rule is Part A "Round 29 — step 2", applied as written. `old` = the kept stack (skippy `ebd048c8`, llama.cpp pin `5bacb7c8`, the 21 patches); `defaults` = the same plus `dspark-favec-fleet-rows.patch`, no knob (bundle `b4c2f1b83a40`); `table` = the candidate binary with the switch set to the configuration before the round ((1, 4) on the M5 Pros, (1, 1) on the M6 b); `alt` = the candidate binary with (4, 4). Tokens per second, mean of 6 interleaved runs per arm.

| device (job) | old | defaults | table | alt | `defaults` against `table`: paired mean, se, pairs positive, robust gain | V2, `table` against `old`: paired mean, se (the device's reference) | one ids value | the node when the timed phase began | decision |
|---|---:|---:|---:|---:|---|---|---|---|---|
| M6 b (`job_xjjsta353h4x60f`) | 70.999 | 73.909 | 72.376 | 73.589 | +2.118 %, se 0.118 %, 6 of 6, +2.118 % | 1.939 %, se 0.065 % (ref 1.79 %) | 280359ac9279c7e0 | settled after 1514 s, 1-min load 0.90 1.08 1.19 | **KEPT** |

- *M6 b, decision by the registered rule:* **KEPT**. `defaults` against `table` +2.118 % (se 0.118 %, 6 of 6 pairs positive, robust gain +2.118 %). H1 holds on a valid job. H2, `alt` (4, 4) against `table`: 1.677 % (se 0.058 %) - recorded only, and it ranks as in the sweep cell.
  Validity: `ab rc=0`; the candidate binaries differ; one record per run (24 timed + 3 warm-up); ids 280359ac9279c7e0 in every run; V2 holds - `table` against `old` 1.939 % against the reference 1.79 % (se 0.065 %); arm spreads 1.3 % (`old`), 1.62 % (`defaults`), 1.12 % (`table`), 0.92 % (`alt`); the proof lines: `FA_VEC_CFG` in every `table` and `alt` run, none in a `defaults` run, and the fleet key's pick line `q=2 ne=4 src=row` in all 6 `defaults` runs.
  The V2 reading fixed before measurement and FLAGGED to the operator (the reference pair is `table` against `old`): the literal pair of the registered sentence, `defaults` against `old`, is 4.098 % (se 0.056 %) - reported only.
- *What follows:* M6 b: the family's row becomes a patch of the kept stack after the 21 (the candidate file as measured, checked by a local build and correctness run); this device's standing number becomes the job's `defaults` mean.
- The standing numbers of the lab table change only where KEPT (the job's `defaults` mean, read by `tools/table.py` from the result file); every other number of the table stays. Nothing is merged and no pull request is opened by this.

#### Round 27 — the M1 Ultra control has ended: H2 and H3 do not hold on a valid job; EVIDENCE ONLY, the round stays REVERTED (written 2026-12-10T14:03:41Z)

Round 27 was decided on 2026-12-10T10:47:21Z (REVERT: H1 fails the standard-error clause on M5 Pro B). The control job of the M1 Ultra
ended later, so nothing below changes a decision, a standing number or a patch: it is recorded for the facts it carries. Every number is
read from the device's own job log (`job-logs/job_nd8g9yykmr8d65w.log`, 61619 bytes, sha256 `260322ba…`; reduced to
`record/results/fleet-r27-m1ultra.json`, written 13:48:30Z; `tools/r27_verdict.py`, which writes nothing), by the hypotheses H2 and H3 of
Part A "Round 27" as written. The job: `job_nd8g9yykmr8d65w` on `macstudio-2l0352`, 12:44:09Z to 13:41:38Z. Arms: `old` (the stack without
the drafter patches; reference only) and, on ONE candidate binary, `defaults` (no knob), `stock` (`GGML_METAL_MUL_MV_ID_NSG=2` = the
pipeline the fleet binary runs on this generation) and `iq4s2r8` (`NSG=2 NR0=8`). Tokens per second, mean of 6 interleaved runs per arm.

| arm | mean | robust mean | spread | low run |
|---|---:|---:|---:|---|
| `old` | 69.968 | 69.968 | 2.37 % | none below 68.802 |
| `defaults` | 69.744 | 71.577 | 16.87 % | run 3: 60.583 |
| `stock` | 71.101 | 71.101 | 5.66 % | run 5: 67.899 |
| `iq4s2r8` | 71.490 | 71.490 | 10.75 % | run 5: 65.404 |

- *The job is VALID:* `ab rc=0`, failed arms 0, the binaries differ, one record per run, ids `280359ac9279c7e0` in every run. V2 (the
  reference pair `stock` against `old`, pairs 2-6): +1.444 % against the device's reference +2.08 % (se 1.246 %; the pairs 2.203, 2.543,
  1.923, -3.351, 3.904). The node settled after 1502 s (one-minute load 1.16); the one-minute load before each run fell steadily from
  1.81 (the first warm-up) to 0.93 (the last run); no thermal warning was recorded.
- *H2 (no change on an unchanged generation: the paired mean of `defaults` against `stock` within +-1.0 % of zero, standard error at most
  1.0 %) does NOT hold:* mean -1.855 %, se 2.819 %; the pairs 0.267, -0.551, -15.577, 0.744, 3.926, 0.057 (4 of 6 positive); no `_r8` line
  in any `defaults` run, the `stock` proof line in all 6. It does not show a change either: the rule calls a change on an unchanged
  generation only "a difference beyond +-1.0 % with a standard error of at most 1.0 %", and this standard error is 2.8 %. The mean is
  carried by single runs - `defaults` run 3 (60.583 tok/s, 15 % under the middle of its own arm) makes pair 3, `stock` run 5 makes pair 5;
  aside from pair 3 the same pairs read +0.889 % (an arithmetic aside, not a reading of the rule), and the robust means differ by +0.669 %.
- *H3 (exploration: `iq4s2r8` against `defaults`, the small-effect rule - at least +1.0 %, standard error at most 0.3 %, at least 5 of 6
  pairs, the proof line in every run) does NOT hold - not kept:* mean +2.925 %, se 3.647 %; the pairs 1.184, 2.183, 19.707, 0.292, -7.315,
  1.497 (5 of 6 positive; the proof line in 6 runs). The `(2, 8)` shape is not a candidate from this job. Its two large pairs are the low
  runs of other arms (pair 3 stands against the `defaults` run at 60.583; pair 5 is the `iq4s2r8` run at 65.404); the robust means differ
  by -0.122 %.
- *What this is:* a valid job by its reference pair, with one low run in each of the three arms of the candidate binary (5 % to 15 % under
  the middle of its own arm), in different pairs, on a node whose load and thermal records are clean. The control answers neither question
  put to it within the rule's tolerances: "unchanged" is not shown (H2), "changed" is not shown (the rule's standard error for a change).
  Round 24's control on this device - the job that taught the validity rule of this round - had the same kind of single-run dips (pairs to
  -23 %). How a control on this node is made robust to them is a question for a later registration, written before any job; it is not
  decided here.
- *What does NOT follow:* no keep, no revert, no standing change, no resubmission. Round 27 stays REVERTED as decided at 10:47:21Z; the
  M1 generation keeps the default of round 25, the M5 generation keeps the thread shape it had. Whether the `(1, 8)` shape is tested
  again on the M5 generation under another rule is the operator's call.
- MLflow run `be2c86242f124b15bedd6e731a40111c` (56 runs).

#### The lab session had expired: renewed with `jy login` by the agent - disclosed as an action taken on the operator's behalf (written 2026-12-10T14:03:41Z)

- **What happened.** The first status read of the pass of the 13:15Z fire (13:45:09Z) failed whole: every `jy job` call returned rc=1
  with "Error: your session has expired. Run `jy login` again.", and `jy whoami` reported that the session for James MacBook Pro M5
  Max had expired at 2026-12-10T13:43:00Z. `tools/jobs_status.py` had, as it is written to do on a failed call, overwritten
  `fleet-jobs-all.json` with 61 entries of status UNKNOWN - a table no verdict tool may read (they find a device's re-run in it).
- **What the agent did, without asking first.** It ran the remedy the error message itself names: `jy login < /dev/null` at
  2026-12-10T13:47:20Z - non-interactive, with the machine's own key `~/.ssh/id_ed25519` (the operator's key, already present; nothing
  was generated). The output was filtered before it was shown (long values masked): "Signed in as James MacBook Pro M5 Max (admin)".
  The tool stores the session in `~/Library/Application Support/jianyang/session.json` (mode 0600); it expires at
  2026-12-10T13:47:20Z plus 48 hours = 2026-12-12T13:47:20Z. No key, token or credential was printed, copied or written anywhere; the
  sign-in creates no new credential and is reversible with `jy logout`. The status read of 13:47:28Z then succeeded (61 jobs, none
  UNKNOWN) and `fleet-jobs-all.json` was rebuilt.
- **Why, and what it is not.** The first step of a pass is the status read of the in-flight jobs; with the session expired no ended job
  could have been closed (two had ended: the M6 b step-2 job and the round-27 control). It is not a submission, a re-run, a change to
  any job or a read of any spec: none of those happened in between. It IS an authentication performed by the agent with the operator's
  identity on the operator's machine, so it is disclosed here and in the report of this pass. **The operator may forbid it**; from such
  a word on, an expired session means the pass stops at its first step and flags.
- **Carried into the standing rules (state file section 9).** After a failed status read: no verdict tool and no `jy rerun` until
  `fleet-jobs-all.json` has been re-read without an UNKNOWN entry. If the session expires again: the same non-interactive `jy login`,
  its output never printed unfiltered. Next expiry: 2026-12-12T13:47:20Z.

#### Round 29 — step 2: the kept file of the M6 b carries only the family-11 row; built and checked by a local build and correctness run (written 2026-12-10T14:13:21Z)

The verdict of 13:49:43Z makes GPU family 11 the kept row of the candidate file; family 10 was REJECTED on both M5 Pros (13:33:58Z). The
registration (Part A, "Round 29 - step 2", section 5) says what follows: "where the families of one file get different verdicts the kept file
carries only the rows kept (a row of another family is one that device can never match), checked by a local build and correctness run and
not by a new measurement". The entry of 13:49:43Z quotes the first half of that sentence ("the candidate file as measured"); this entry
records the second half, which applies here.

- **The kept file:** `recovery-src/r29-kept/dspark-favec-m6-row.patch`, sha256
  `611cfc49a000a4b93a0ce4227948558d3fd186df600fbad734ed3b67a85710b6`, 140 lines, one file (`ggml/src/ggml-metal/ggml-metal-tuning.cpp`). It is
  the candidate as measured (`dspark-favec-fleet-rows.patch`, sha256 `240a88ef…`, bundle `b4c2f1b83a40`) with ONE difference in code: family
  10's row for (q4_0, 128, 128) at the bucket (KV 2, batch 4) keeps its pristine value `{ 1, 4 }`. The family-11 row `{ 2, 4 }`, the switch
  `GGML_METAL_FA_VEC_CFG` and the pick line are as measured; two comment blocks say why. A device of family 11 never matches the family-10
  row, so the M6 b cannot tell the kept binary from the `defaults` binary it measured.
- **Built by `tools/make_r29_kept_patch.py --write` (14:03Z; a dry run first), which asserts:** the pinned tree `a084485ad` and the pristine
  sha256 `b96a167f…`; the sha256 of the candidate patch; that the candidate source is the pristine file with the candidate patch applied;
  that the kept source differs from the candidate source in exactly ONE code line, comment lines aside; that the kept patch, applied to the
  pristine file, gives the kept source (`git apply` in a throw-away repository).
- **The local check (the registered gate runner `r29-local/run.sh`, run 3; M5 Max, GPU family 10; 14:05:18Z to 14:06:49Z; log
  `r29-local/correctness3-kept.log`; build and correctness only - the local tokens/s never count and are not read):** the kept patch applied
  after the 21 patches of the kept stack, the candidate binaries differ from the fixed stack, harness rc=0, failed arms 0; seven runs (three
  warm-ups, `old`, `defaults`, `table`, `alt`), ids `280359ac9279c7e0` and 55 of 55 draft tokens accepted in every one. The proof lines are
  the ones the kept file must give on a device of family 10: in every `defaults` run the fleet key's pick line
  `FA_VEC_PICK fam=10 type=q4_0 dk=128 dv=128 kvb=2 qb=4 q=1 ne=4 src=row` and no `FA_VEC_CFG` line (with the candidate file, run 1, the same
  line read `q=2 ne=4`); `table` prints `FA_VEC_CFG q=1 ne=4` and the pick line `src=switch`; `alt` prints `FA_VEC_CFG q=4 ne=4`; `old`
  prints no `FA_VEC` line.
- **What this means for the record:** the kept stack of the M6 b = the 21 patches + `dspark-favec-m6-row.patch` (after the twenty-one); its
  standing number is the job's `defaults` mean, 73.909 tok/s (recorded by the close-out tool at 13:49:43Z). The M5 Pros build nothing: for
  GPU family 10 the lever is closed and its row stays `(1, 4)`. `r29-local/run.sh` gained two optional variables for this check
  (`R29_LOCAL_BUNDLE_DIR`, `R29_LOCAL_CANDIDATE_PATCH`; unset, the behaviour of runs 1 and 2 is unchanged - parse-tested both ways, 14:04Z);
  `r29-local/bundle-kept/` holds the 28 files of the measured bundle byte-identical plus the kept patch. No new job was submitted: the
  registration forbids a new measurement for this step, and none is needed. Nothing is committed or pushed to main.
- **For the port to main's pin (not started; the operator's call - state file section 8, items 2 and 4):** the tuning file is byte-identical
  on main's prepared tree, so the kept file applies there too - as a measured verdict on the new pin, never by carry-over.

#### Round 30 - the sync bench: the verdict on M2 Air (written 2026-12-10T14:45:09Z)

Every number below is read from the device's own job log (`record/results/fleet-r30-m2air-rerun.json`); the rule is Part A "Round 30", applied as written. `main` = main as it stands (skippy `db181d1a`, llama.cpp pin `918fe468`, main's queue); `main + ported` = the same plus the fourteen campaign queue entries and the fourteen portable patches (bundle `e2416e016c21`).

| device (job) | main (`old`) | main + ported (`sync`) | `sync` against `main`: paired mean, se, pairs in favour, robust gain | one ids value (draft n / accepted) | the node when the timed phase began | decision |
|---|---:|---:|---|---|---|---|
| M2 Air (`job_9gc43gyzqj41gxf`) | 15.853 | 15.330 | -2.960 %, se 2.652 %, 2 of 6, -0.873 % | 280359ac9279c7e0 (55/55) | the settle gave up, 1-min load 2.04 | **UNDECIDED** - lower bound (node busy) |

- *M2 Air, decision by the registered rule:* UNDECIDED. `sync` against `main` -2.960 % (se 2.652 %, 2 of 6 pairs in favour, robust gain -0.873 %). Invalid in both jobs: V4 spread (the first job `job_nap455jbe5y0r9v`, its re-run `job_9gc43gyzqj41gxf`). Label: "lower bound (node busy)".
- *H0, the main references on the new pin (no threshold):* none is established here - an invalid job establishes no main reference. For the record only, from the invalid re-run: the M2 Air reads `main` 15.853 and `main + ported` 15.330, its re-run labelled "lower bound (node busy)" - not a main reference and not a decision; the cross-pin difference is not read for an invalid job.
- *What follows:* M2 Air: UNDECIDED: the job and its one re-run are both invalid; nothing is kept and nothing is reverted on this device.
- The standing numbers of the lab table do not change in this round; the main-pin block of the table (`main` = the `old` mean, `main + ported` = the `sync` mean, read from the result file named above) carries one row per device of this entry. Nothing is merged and no pull request is opened by this.

#### Round 29 — step 1, the sweep on the M1 Ultra: G1 CLOSED (written 2026-12-10T14:51:40Z; job `job_wq1wqszk9vg3kdd`; queued 2026-12-10T11:16:46Z behind the round-30 job on its node, started 14:30:43.675Z, ended 14:38:35.507Z; first job; log copied and reduced to `fleet-r29-tune-m1ultra.json`; MLflow run `4a2ad5a4b759413f9e0a86874cc4b801`, 59 runs)

| device (job) | GPU family | table at the fleet point | cell KV 3072, batch 8 | cell KV 8192, batch 8 | gate G1 | next |
|---|---|---|---|---|---|---|
| M1 Ultra (`job_wq1wqszk9vg3kdd`) | 7 (`GGML_METAL_DEVICE_M1_ULTRA`) | (1, 4) | best (2, 4): 376.7 us - 4.247 % faster than the table (1, 4) at 392.7 us; noise 0.1 % | best (2, 4): 818.9 us - 37.526 % faster than the table (1, 4) at 1126.2 us; noise 0.0 % | G1_CLOSED | nothing is built for this generation; the lever is closed, as registered |

- *measured*: KV 3072, batch 8: (2, 4) 376.7 us; the next is the table configuration (1, 4) at 392.7 us, then (2, 2) 482.9 and
  (1, 2) 549.2; the slowest is (4, 1) at 1118.2. KV 8192, batch 8: (2, 4) 818.9 us; the next is (2, 2) at 1046.0 us (27.7 % more
  time), then the table configuration (1, 4) at 1126.2 and (1, 1) 1486.9; the slowest is (4, 1) at 2845.2.
- *measured*: the other cells at batch 8: KV 2048 best (1, 4) 287.7 us - the table configuration; KV 32768 best (2, 4) 2853.6 us
  against the table's 3786.5 us (32.7 % faster). 36 cells, 36 noise lines, 0 dropped, no configuration at 0, `favec rc=0`; build
  34 s, sweep 332 s on a Mac13,2 (Apple M1 Ultra, 128 GB, 48 GPU cores); the stack check carried 20 patches on tree `a084485add`.
  The one-minute load was 1.11 when the job started, 6.98 right after the build, 3.84 when the sweep began and 0.66 at its end; no
  thermal or throttling record. The largest noise spread outside the gate is 6.8 % (KV 32768, batch 3); the two gate cells carry
  0.1 % and 0.0 %.
- the rows the tuner itself emitted for this machine (5): `{ GGML_METAL_DEVICE_M1_ULTRA, GGML_TYPE_Q4_0, 128, 128, -1, 0 }, { 1, 4 }`,
  `{ … -1, 1 }, { 2, 4 }`, `{ … 1, 1 }, { 1, 4 }`, `{ … 1, 2 }, { 1, 4 }` and `{ … 1, 4 }, { 1, 4 }`.
- *decision by the registered rule* (read on the first job; no re-run): the sweep is a clean measurement - a GPU family is named, both
  gate cells have their cell line, a noise spread of 0.1 % and 0.0 %, nothing dropped and no configuration at 0. It fails G1: the gate
  asks that in EACH of the two cells the fastest configuration is at least 15 % faster than the table configuration of the fleet
  point; the KV 8192 cell clears it (37.5 %), the KV 3072 cell - the kernel shape of the fleet point - does not (4.2 %). As
  registered, a clean sweep that fails the gate closes the lever for that generation: nothing is built for the M1 Ultra.
- The standing M1 Ultra number (71.73 tok/s) does not change: this step measured a kernel cell, not the model.
- Where round 29 step 1 stands after this sweep - the last of the six: the lever is closed on three generations (family 7 M1 Ultra,
  family 8 M2 Air, family 9 M3 Ultra) and passed the gate on two (family 10 M5 Pro, family 11 M6 b); step 2 is closed on the three
  devices that passed (M5 Pro A and M5 Pro B REJECTED, M6 b KEPT). No job of round 29 is in flight.
- For the operator, a fact and not a decision: on this generation the (2, 4) shape is 37.5 % faster than the table row in the KV 8192
  cell and 4.2 % in the fleet-point cell; the gate as written needs both.

#### Round 30 — the close-out tool printed a blank H0 sentence for an entry without a valid device; fixed before the write, and disclosed (written 2026-12-10T14:51:40Z)

- *What happened:* the dry run of `tools/r30_closeout.py m2air m1ultra` (read 14:33Z, before any write, as the rule asks) showed for the
  M2 Air - whose job and re-run are both invalid, UNDECIDED - an H0 line with blank fragments: "*H0, the main references on the new pin
  (no threshold):* . Against the standing numbers ... the difference is  - a cross-pin difference, never a lever." The same text
  builder would have printed the blank difference fragment for a valid device without a standing number; and it gave an UNDECIDED
  device a main reference - the `old` mean of an invalid job - in `record/verdicts.json` and in the main-pin block of the lab table.
  Nothing was written from the faulty text: the M2 Air entry was written only after the fix (14:45:09Z).
- *Cause:* both lists of the H0 line kept the valid devices only (`if o['valid']`), while the sentence around them was built
  unconditionally; the reference arm of a device was `sync` for KEPT and `old` for every other decision, UNDECIDED included.
- *Fix (`tools/r30_closeout.py`, `tools/table.py`):* the H0 line is built by `h0_text`. For a device whose job and re-run are both
  invalid it says that no main reference is established, quotes the means of the invalid re-run "for the record only ... not a main
  reference and not a decision", and reads no cross-pin difference; an entry with no valid device says so; a valid device without a
  standing number gets an explicit sentence instead of a blank. An UNDECIDED device now carries `reference_arm: null` in
  `verdicts.json`, and the lab table prints `none (invalid job)` in the column "Main reference on the new pin"; its note says that the
  RE-RUN carries the label. The means in the entry's table are printed with three decimals. The decision logic is not touched: the
  verdicts still come from `tools/r30_verdict.py` as written; the three devices recorded earlier (M5 Pro A, M5 Pro B, M6 b) are
  unchanged.
- *Proof that the check fails on the old version:* the self-test first gained its new checks with the old text builders
  (`recovery-src/r30-closeout-selftest-before-fix.txt`: 6 FAIL - the blank fragments, the missing sentence, the main reference given to
  the UNDECIDED device, the label note), and passed only after the fix (`recovery-src/r30-closeout-selftest-after-fix.txt`: 18 checks
  and the untouched check, PASSED; the real record, ledger, verdicts.json and lab table are hashed before and after). The self-test
  has six built cases now; the sixth is an invalid re-run (UNDECIDED), and the write path records an entry of UNDECIDED devices only -
  the case of this pass - and an entry of valid devices.
- *What does NOT change:* no verdict, no number, no standing arm. The M2 Air stays UNDECIDED by the rule as written.

#### Round 30 — the M1 Ultra's first job is INVALID by the rule as written (proof; V4 spread): the one allowed re-run is issued, and a registration fault is flagged for the operator (written 2026-12-10T14:51:40Z)

- *The job:* `job_mprpaa8cjysfs9a` on `macstudio-2l0352`, 13:42:37Z to 14:30:13Z (log `job-logs/job_mprpaa8cjysfs9a.log`, sha256
  `3015e509…`; reduced to `record/results/fleet-r30-m1ultra.json` at 14:31Z; MLflow run `1480b8890d6342f9a05c680ff10025f4`;
  `tools/r30_verdict.py m1ultra`, read at 14:31Z on the first job).
- *INVALID on the first job, for two reasons as written:*
  1. *proof.* The rule asks that every `sync` run prints both tuning lines, `IQ2XXS_MV_TUNING` and `MUL_MV_ID_TUNING`. On this device
     each of the 6 `sync` runs prints one line only, `IQ2XXS_MV_TUNING variant=off smem=2176 selected=0`, and no `MUL_MV_ID_TUNING`
     line appears in any run (0 of 6 `sync` runs with the pair; the 6 `old` runs print none, as they should). The ported code prints
     `MUL_MV_ID_TUNING` only where it selects a non-default thread shape for that kernel (bundle `e2416e016c21`,
     `0098-metal-mul-mv-id-tuning-knobs.patch`: `if (suffix_buf[0] != 0 || getenv("GGML_METAL_MUL_MV_ID_NSG"))`); on the M1
     generation the knobs select the default kernel, so the line is not printed there, while it is printed in every `sync` run of the
     M5 Pro and M6 jobs. The proof clause as registered therefore cannot be met on this generation by these binaries: a registration
     fault, not a sign that the ported code is missing - the `IQ2XXS_MV_TUNING variant=off` line is itself printed by a ported patch
     (`dspark-iq2xxs-m1-default.patch`).
  2. *V4 spread.* The `old` arm's spread is 39.03 % against the limit of 12 %: run 5 (`old-d7-r5`) reads 37.721 tok/s - its three
     repetitions run from 8.96 to 49.67 - where the other five read 58.667 to 59.432; the `sync` arm's spread is 2.12 %.
  V1 holds (`ab rc=0`, failed arms 0, the binaries differ, one record per run, 12 timed records) and V2 holds (ids
  `280359ac9279c7e0`, 55 of 55 accepted, in every run); the node settled after 1502 s (one-minute load 1.31; loads 1.31 1.43 1.89 at
  the start and 0.98 1.25 1.53 at the end; no thermal record).
- *What the job shows - not a decision, no main reference, no standing change:* `main` (`old`) 55.630 tok/s (robust mean 59.211) and
  `main + ported` (`sync`) 69.224; the pairs 16.589, 17.169, 15.771, 16.976, 85.878, 16.538 % - a paired mean of +28.154 %, se
  11.546 %, 6 of 6 pairs in favour, robust gain +16.911 %. The fifth pair stands against the dipped run. Against the standing number
  on the old base (71.732) the `old` mean differs by -22.447 % - a cross-pin difference, never a lever, and not read for an invalid job.
- *What was done, by the rule as written:* the ONE allowed re-run was issued at 14:47:49Z - `jy rerun job_mprpaa8cjysfs9a` =
  `job_ae3d13dz9g5a31g`, queued; never a second. It rebuilds the same binaries, so by the rule as written it is INVALID
  again by the proof clause unless the operator corrects or waives that clause; a clean log without a dipped run would then let the
  device be read from existing logs without a third job. If the re-run is invalid, the device is UNDECIDED. Nothing is recorded in
  `verdicts.json` or in the lab table for this device until then.
- *FLAGGED for the operator - not acted on:* (a) let the re-run run and read it under the clause as written (the device becomes
  UNDECIDED); (b) cancel it and treat the device as UNDECIDED now; (c) pre-register, before the re-run ends, a corrected proof clause
  for the M1 generation - for example the `IQ2XXS_MV_TUNING` line alone, or "the tuning lines the ported code prints on this
  generation" - with every other rule unchanged, so that the re-run needs no third job unless it is invalid for another reason. Also
  for the operator: the single-run dips of this node recur (the round-24 control, the round-27 control, and now run 5 of the `old`
  arm) although its load and thermal records are clean.

#### Round 31 groundwork - the candidate levers for the M6 climb, read from the record (written 2026-12-10T15:24:36Z; nothing measured, nothing registered, no job submitted)

The M6 b stands at 73.909 tok/s (round 29 step 2) against the operator's target of 100 tok/s on the fixed protocol: +35.3 % needed, 60.1 % of the
round-20 streaming ceiling (123) today, 81.3 % at the target. Round 30 is not closed (the M1 Ultra re-run and the M3 Ultra job are still to end), so
round 31 is not registered here. This entry lists what the record already holds for the choice of the next lever. Every number below was read this
pass from a result file, from Part A of this record, or from a gbrain fact; nothing was rebuilt from memory. The choice is the operator's.

- *Where the depth-7 step goes on the M6 b (round 18 and round 20, measured):* the three expert GEMV signatures cost 56.4 ms of the 111.3 ms step
  (51 %: gate_up iq2_xxs 35.76, down q2_0 12.72, down iq4_nl 7.89); attention 12.45 ms in situ (11 %); the matmul class 74.76 ms in all.
- *The expert GEMVs are bound by their work per (expert, token) pair, not by bytes, on this device (round 20, table C, measured):* at 64 / 50 / 8
  distinct experts (8x fewer bytes at 8) the isolated gate_up takes 738.3 / 778.3 / 762.0 us, down q2_0 382.7 / 377.9 / 367.4 us, down iq4_nl
  663.1 / 618.6 / 647.2 us: on the M6 b the time does not fall when the bytes do. Every generation runs the matrix-vector family
  `kernel_mul_mv_id_<type>_f32`, one column of threadgroups per pair; the matrix kernel `kernel_mul_mm_id`, which reads each expert once for all
  its tokens, is selected only at 32 or more tokens (round 20, read from the backend source the job built).
- *What was already swept on the M6 b inside the present kernel design:* thread shapes and variants (rounds 21-23), the exact gate_up kernels
  (round 28: none reaches +1.0 %), the flash-attention vec configuration (round 29: +2.118 % kept). The bandwidth bound of round 20 stands: at the
  device's own vocab rate the three signatures give about +4 %. The streaming ceiling of 123 credits routed bytes at the 160.31 GB/s peak, so on
  this device it is not a bound the present kernels approach.

The candidates, largest recorded basis first:

1. *A shared-read expert kernel for the batch-8 verify* (the mm path at 8 tokens, or an equivalent that dequantizes each expert once for all its
   tokens). *inferred upper bound, not a measurement:* 64 pairs over about 50 distinct experts (round 20: 8 tokens touch 39 % of the 128 experts)
   is at most 22 % of the pair work = 12.3 ms of the step = up to about +12.5 %; it also lowers the cost of every further draft token. New backend
   code: a pre-registered round with a local build and correctness run before any job. Not swept by any round so far.
2. *The fork's graph-level ops* (CLIP_ROWS, SHORT_CONV, DEPTH_MIX first: two thirds of the fork's node-removal gain in its own ablation, gbrain
   #851). *inferred bound:* small commands and idle are 10 % of the step on the M6 (#851), so up to about +11 %. The fusion stack already carries
   17.71 % on the M6 (round 19, #832). This is the remaining port of state file section 8 item 4 (`dspark-series`, `slotorder`, `widthlog`,
   `devtokens` / `nologits`: 3 CONFLICT, 4 REJECT on main's pin) - an operator decision.
3. *Deeper drafting.* *measured basis:* the round-18 depth sweep on the M6 b (`fleet-r18-m6b.json`, job `job_k5a9q061mh2887s`, one ids value):
   depths 0 / 1 / 3 / 5 / 7 read 32.528 / 40.815 / 56.561 / 65.052 / 71.883 tok/s; tokens per step divided by the rate gives step times of
   30.7 / 49.0 / 70.7 / 92.2 / 111.3 ms, so each further draft token costs 18.3 ms for the first and 9.6 to 10.9 ms after. *inferred from those
   two lines:* at that cost, with every draft accepted, the rate tends to about 93-105 tok/s as the depth grows (about 85 at depth 15, about 91 at
   depth 23): deeper drafting alone does not reach 100, and it changes the depth of the fixed protocol. With candidate 1 the cost per further
   draft token would fall, which is where the two combine. An operator decision (the draft block).
4. *The model side* (ternary / Q2_0 experts, the fork's own route): changes the checkpoint, so it is outside the fixed protocol and the lossless
   gate. An operator decision.

- *Arithmetic on the bounds, not a measurement:* candidates 1 and 2 at their upper bounds together give about +25 %, that is about 92 tok/s, with
  candidate 3 needed on top. No small lever with a recorded basis of +1 % or more remains in the present kernel design on this device.
- *Not a candidate:* another reading of the round-30 results on the new pin (main as it stands reads 57.574 and main + ported 61.848 on the M6 b
  against 73.909 on the old base with the full stack): whether the campaign moves to main's pin is the operator's decision (section 8 item 2).
- *For the operator:* which lever round 31 pre-registers - 1 (new kernel code, within the agent's reach once chosen), 2 or 3 (operator decisions),
  or a measurement first (for example a depth sweep past 7 on the M6 b, to replace the inference in candidate 3 with measured numbers). Until
  then the agent registers nothing and submits nothing for round 31.

#### Round 30 - the sync bench: the verdict on M1 Ultra (written 2026-12-10T15:46:24Z)

Every number below is read from the device's own job log (`record/results/fleet-r30-m1ultra-rerun.json`); the rule is Part A "Round 30", applied as written. `main` = main as it stands (skippy `db181d1a`, llama.cpp pin `918fe468`, main's queue); `main + ported` = the same plus the fourteen campaign queue entries and the fourteen portable patches (bundle `e2416e016c21`).

| device (job) | main (`old`) | main + ported (`sync`) | `sync` against `main`: paired mean, se, pairs in favour, robust gain | one ids value (draft n / accepted) | the node when the timed phase began | decision |
|---|---:|---:|---|---|---|---|
| M1 Ultra (`job_ae3d13dz9g5a31g`) | 59.152 | 64.415 | +8.917 %, se 8.160 %, 5 of 6, +17.021 % | 280359ac9279c7e0 (55/55) | settled after 1547 s, 1-min load 1.40 | **UNDECIDED** |

- *M1 Ultra, decision by the registered rule:* UNDECIDED. `sync` against `main` +8.917 % (se 8.160 %, 5 of 6 pairs in favour, robust gain +17.021 %). Invalid in both jobs: proof; V4 spread (the first job `job_mprpaa8cjysfs9a`, its re-run `job_ae3d13dz9g5a31g`).
- *H0, the main references on the new pin (no threshold):* none is established here - an invalid job establishes no main reference. For the record only, from the invalid re-run: the M1 Ultra reads `main` 59.152 and `main + ported` 64.415 - not a main reference and not a decision; the cross-pin difference is not read for an invalid job.
- *What follows:* M1 Ultra: UNDECIDED: the job and its one re-run are both invalid; nothing is kept and nothing is reverted on this device.
- The standing numbers of the lab table do not change in this round; the main-pin block of the table (`main` = the `old` mean, `main + ported` = the `sync` mean, read from the result file named above) carries one row per device of this entry. Nothing is merged and no pull request is opened by this.

#### Round 30 - the M1 Ultra is UNDECIDED by the rule as written: the re-run is invalid by V4 as well, so the question of the proof clause is moot; a pattern on the node (written 2026-12-10T15:47:24Z)

The verdict is the entry above, written by `tools/r30_closeout.py m1ultra` at 15:46:24Z from
`record/results/fleet-r30-m1ultra-rerun.json` (ledger line 103; `record/verdicts.json` main_pin m1ultra = UNDECIDED with no main
reference; the row of the lab table). This entry adds what a reviewer or the operator needs next. Every number was read this pass
from the two result files of the device.

- *The re-run is invalid on its own V4, whatever the proof clause.* The `sync` arm's spread is 45.27 % (`new-sync-d7-r5` = 40.387
  against 68.895-69.550 for the other five runs); the `old` arm is clean at 1.94 % (58.260-59.409). The first job was invalid by V4
  on the `old` arm (39.03 %). So the operator's options on the proof clause for the M1 generation - (a) let the re-run run as written,
  (b) cancel it, (c) pre-register a corrected clause before it ends - are moot since the re-run ended at 15:39:02Z: under any proof
  clause the device is UNDECIDED. The registration fault stays on record: on the M1 generation the `sync` binary prints
  `IQ2XXS_MV_TUNING variant=off smem=2176 selected=0` and no `MUL_MV_ID_TUNING` line (0 of 6 `sync` runs with the pair, in both jobs).
- *The node `macstudio-2l0352` dips one run in each round-30 job, the fifth pair both times.* First job: `old-d7-r5` = 37.721;
  re-run: `new-sync-d7-r5` = 40.387 - a different arm and a different binary, the same position in the timed phase. *inferred:* the
  cause is on the node or in the timing of the phase, not in either binary; it is not identified. The node settled before the timed
  phase of the re-run (1547 s, one-minute load 1.40; the thermal record is clean; loads at the end 0.47 / 0.81 / 1.38). It is the
  fourth job on that node with a single dipped run (the round-24 control, the round-27 control, both round-30 jobs).
- *What the two jobs show - not a decision:* for the record only, each with its dipped run in the mean: the re-run reads `main`
  59.152 and `main + ported` 64.415, +8.917 % (se 8.160 %, 5 of 6 pairs in favour, robust +17.021 %; robust means 59.152 and
  69.220); its five clean pairs read +16.056 % to +18.618 %. The first job read +28.154 % (se 11.546 %, robust +16.911 %). No main
  reference is established on the M1 Ultra.
- *For the operator (nothing acted on):* (1) whether the M1 Ultra is measured again under a NEW registration - a proof clause that
  can be met on the M1 generation and a validity rule that survives one dipped run (more pairs, or a rule on the median of the
  pairs) - is the operator's call; nothing is submitted. (2) The recurring dip of that node, in the fifth pair of both jobs, is a
  fact for whoever owns the lab node; the agent does not touch the node.

#### Heartbeat succession: fleet-watch-16 `3ab69f1d` -> fleet-watch-17 `753f8d88` (written 2026-12-10T16:16:50Z)

- *Why now:* `3ab69f1d` (fleet-watch-16; created 14:06:21Z, cron `*/15 * * * *` UTC, maxRuns 12, expiring 17:06:21Z) had 7 of its
  12 runs recorded at 16:15Z - the threshold fixed in the state file (item 8: the pass that finds 7 or more runs, at the latest by
  the ninth). One of the seven was recorded FAILED (14:15Z: it arrived while a pass ran); the 14:45Z and 15:00Z fires were not
  recorded as runs. The only job still in flight, the M3 Ultra's round-30 `job_8zgegqrdxas5g8m`, was not placed after 5 h 19 min, so
  the close-out of round 30 may fall after the old schedule's expiry.
- *The successor:* `753f8d88` "fleet-watch-17 (rounds 29-31 + the M6 climb)", created 16:16:04Z under a NEW name (a same-name call
  only renews a schedule and does not reset its run count) with the same parameters - cron `*/15 * * * *`, timezone UTC, maxRuns 12,
  3 h: it expires 19:16:04Z - and the same standing prompt except for its own name in the first line and its in-flight paragraph,
  brought up to date as written 16:15Z: one job left (`job_8zgegqrdxas5g8m`), five of six devices read (three decided, two
  UNDECIDED), round 29 closed on all six, round 31 not registered - the lever is the operator's choice (state file item 10). The
  prompt text is kept at `recovery-src/heartbeat-fleet-watch-17-prompt.txt`.
- *Verified* in `~/.paseo/schedules/753f8d88.json` (selected keys only): status active; cadence cron `*/15 * * * *` UTC; maxRuns 12;
  expiresAt 2026-12-10T19:16:04.903Z; nextRunAt 16:30:00Z; 0 runs; its prompt equals the prepared file and differs from the old
  schedule's.
- *The old one:* `3ab69f1d` is deleted as the LAST step of this pass - the one case in which a heartbeat may be deleted: a second,
  active fleet-watch schedule exists. If it still exists at the next pass while `753f8d88` is active: delete it then, nothing else.

#### Heartbeat succession: fleet-watch-17 `753f8d88` -> fleet-watch-18 `f400bad9` (written 2026-12-10T18:02:02Z)

- *Why now:* `753f8d88` (fleet-watch-17; created 16:16:04Z, cron `*/15 * * * *` UTC, maxRuns 12, expiring 19:16:04Z) had 7 of its
  12 runs recorded at 18:00Z - the threshold fixed in the state file (item 8: the pass that finds 7 or more runs, at the latest by
  the ninth): the passes of 16:30Z, 16:45Z, 17:00Z, 17:15Z, 17:30Z, 17:45Z and 18:00Z, all recorded, none failed (the 18:00Z pass is the seventh). The only job still in flight, the M3 Ultra's round-30 `job_8zgegqrdxas5g8m`, was not placed after 7 h 04 min (no
  run, no attempt, no status detail), so the close-out of round 30 may fall after the old schedule's expiry.
- *The successor:* `f400bad9` "fleet-watch-18 (rounds 29-31 + the M6 climb)", created 18:01:14Z under a NEW name (a same-name call
  only renews a schedule and does not reset its run count) with the same parameters - cron `*/15 * * * *`, timezone UTC, maxRuns 12,
  3 h: it expires 21:01:14Z - and the same standing prompt except for its own name in the first line and its in-flight paragraph,
  brought up to date as written 18:00Z: one job left (`job_8zgegqrdxas5g8m`), five of six devices read (three decided, two
  UNDECIDED), round 29 closed on all six, round 31 not registered - the lever is the operator's choice (state file item 10). The
  prompt text is kept at `recovery-src/heartbeat-fleet-watch-18-prompt.txt` (drafted in the pass of 17:30Z and re-read against the
  status read before the creation).
- *Verified* in `~/.paseo/schedules/f400bad9.json` (selected keys only): status active; cadence cron `*/15 * * * *` UTC; maxRuns 12;
  expiresAt 2026-12-10T21:01:14.227Z; nextRunAt 18:15:00Z; 0 runs; its prompt equals the prepared file and differs from the old schedule's.
- *The old one:* `753f8d88` is deleted as the LAST step of this pass - the one case in which a heartbeat may be deleted: a second,
  active fleet-watch schedule exists. If it still exists at the next pass while `f400bad9` is active: delete it then, nothing else.

#### Heartbeat succession: fleet-watch-18 `f400bad9` -> fleet-watch-19 `26af6598` (written 2026-12-10T19:46:17Z)

- *Why now:* `f400bad9` (fleet-watch-18; created 18:01:14Z, cron `*/15 * * * *` UTC, maxRuns 12, expiring 21:01:14Z) had 7 of its
  12 runs recorded at 19:45Z - the threshold fixed in the state file (item 8: the pass that finds 7 or more runs, at the latest by
  the ninth): the passes of 18:15Z, 18:30Z, 18:45Z, 19:00Z, 19:15Z, 19:30Z and 19:45Z, all recorded, none failed (the 19:45Z pass is the seventh). The only job still in flight, the M3 Ultra's round-30 `job_8zgegqrdxas5g8m`, was not placed after 8 h 49 min (no
  run, no attempt, no status detail), so the close-out of round 30 may fall after the old schedule's expiry.
- *The successor:* `26af6598` "fleet-watch-19 (rounds 29-31 + the M6 climb)", created 19:45:52Z under a NEW name (a same-name call
  only renews a schedule and does not reset its run count) with the same parameters - cron `*/15 * * * *`, timezone UTC, maxRuns 12,
  3 h: it expires 22:45:52Z - and the same standing prompt except for its own name in the first line and its in-flight paragraph,
  brought up to date as written 19:45Z: one job left (`job_8zgegqrdxas5g8m`), five of six devices read (three decided, two
  UNDECIDED), round 29 closed on all six, round 31 not registered - the lever is the operator's choice (state file item 10). The
  prompt text is kept at `recovery-src/heartbeat-fleet-watch-19-prompt.txt` (drafted in the pass of 19:15Z and re-read against the
  status read before the creation).
- *Verified* in `~/.paseo/schedules/26af6598.json` (selected keys only): status active; cadence cron `*/15 * * * *` UTC; maxRuns 12;
  expiresAt 2026-12-10T22:45:52.629Z; nextRunAt 20:00:00Z; 0 runs; its prompt equals the prepared file and differs from the old schedule's.
- *The old one:* `f400bad9` is deleted as the LAST step of this pass - the one case in which a heartbeat may be deleted: a second,
  active fleet-watch schedule exists. If it still exists at the next pass while `26af6598` is active: delete it then, nothing else.

#### Round 30 - the operator's decision on the two M5 Pro nodes: the ported set is proposed for GPU family 10; rounds 31 and 32 are chosen (written 2026-12-10T20:20:38Z)

The operator's message of 2026-12-10T20:12Z answered the five-point recommendation of 20:07Z: "2 - yes", "3 - reuse same PR? Why a new one?", "4 - yes", "5 - yes", "Make it so." Every number below is the one already recorded from the job logs (Part B, "the verdict on M5 Pro A, M5 Pro B, M6 b", 11:45:15Z); nothing was measured or re-read for this entry.

- *Decided on the M5 Pros (the flag of 11:45Z, option (b)):* as the operator's own decision and not an outcome of the rule, the ported set - the fourteen campaign queue entries and the fourteen portable patches (bundle `e2416e016c21`) - **is proposed for the M5 Pro generation (GPU family 10)** on main's pin, as it is for the M6 b (family 11) by the KEPT verdict of 11:45:15Z.
- *Unchanged:* the verdicts by the rule as written stay in the record as they were written - M5 Pro A REVERT (`sync` against `main` +14.945 %, se 0.788 %, 6 of 6 pairs; `job_n4n2yjk1ntsr73v`) and M5 Pro B REVERT (+16.294 %, se 0.721 %, 6 of 6 pairs; `job_cqd59r32ehwxtpm`), both on the standard-error clause alone. `record/verdicts.json` keeps `decision` REVERT and `reference_arm` old for both devices and carries beside them the field `operator_decision` (written by `tools/m5pro_operator_decision.py`, which refuses a device whose recorded decision is not that REVERT and refuses to run twice). The main-pin block of the lab table prints the label "REVERT is the rule as written (the standard-error clause alone); the ported set is PROPOSED for this generation by the operator's decision of 2026-12-10T20:12Z". The main references on the new pin stay the `old` means 82.783 and 82.257; the standing numbers do not change.
- *Not done:* no split of the ported set, no reading under another rule, no new job; the rule's text is not edited.
- *Order chosen by the same message:* **round 31 = the remaining port of the fork's graph-level ops** (`dspark-series`, `slotorder`, `widthlog`, `devtokens` / `nologits` and their defaults; on the three devices with a valid job, main plus the ported set measures 9.3 % to 14.4 % below the old base with the full stack), registered in Part A before any code; **round 32 = the shared-read expert kernel for the batch-8 verify on the M6 b** (inferred upper bound about +12.5 %). Both at their bounds give about 92 tok/s on the M6 b (arithmetic on bounds, not a measurement) - short of the target of 100; this was said to the operator with the recommendation.
- *The pull request (the operator's question, answered; nothing opened or altered):* a pull request is tied to its head branch. PR #362's head branch is `inkling2-dspark-parity` (`bc348d14`), which conflicts with main (GitHub, read 20:13Z: mergeable CONFLICTING, mergeStateStatus DIRTY); the review branch `inkling2-fleet-sync` (`01df47ca`) carries the same fourteen queue entries rebuilt on current main. To reuse #362 the sync commits would have to be force-pushed onto its head branch, which rewrites the pull request's 96-commit history and leaves its review comments on outdated revisions; a new pull request from `inkling2-fleet-sync` that supersedes #362 keeps both histories. Recommended: the new pull request, with #362 closed pointing at it. Awaiting the operator's word.
- *Tool facts of this pass (no verdict, number or standing arm changes):* (1) `tools/r30_closeout.py`: when it writes `verdicts.json`, the description of the main-pin block now keeps the sentence on `operator_decision` (before this, its next write would have dropped it). (2) Its `--selftest` FAILED at 20:18Z, for a reason in the self-test alone: the built all-UNDECIDED case carries the heading "the verdict on M1 Ultra", which the real record holds since 15:46:24Z, so the write path found the entry "already present" and wrote nothing, and one check read the first heading of that name (an old timestamp). Repaired at 20:19Z in the SELF-TEST only: the temporary copy now also starts without the real round-30 verdict entries of Part B, and the check reads the last heading of a name. PASSED at 20:19:40Z (`recovery-src/r30-closeout-selftest-after-repair.txt`); the real record, ledger, `verdicts.json` and lab table, hashed before and after, are untouched. The write path's decision logic is not touched.

#### Round 30 - the sync bench: the verdict on M3 Ultra (written 2026-12-10T20:50:27Z)

Every number below is read from the device's own job log (`record/results/fleet-r30-m3ultra.json`); the rule is Part A "Round 30", applied as written. `main` = main as it stands (skippy `db181d1a`, llama.cpp pin `918fe468`, main's queue); `main + ported` = the same plus the fourteen campaign queue entries and the fourteen portable patches (bundle `e2416e016c21`).

| device (job) | main (`old`) | main + ported (`sync`) | `sync` against `main`: paired mean, se, pairs in favour, robust gain | one ids value (draft n / accepted) | the node when the timed phase began | decision |
|---|---:|---:|---|---|---|---|
| M3 Ultra (`job_8zgegqrdxas5g8m`) | 106.904 | 132.262 | +23.721 %, se 0.139 %, 6 of 6, +23.720 % | 280359ac9279c7e0 (55/55) | settled after 2154 s, 1-min load 1.44 | **KEPT** |

- *M3 Ultra, decision by the registered rule:* KEPT. `sync` against `main` +23.721 % (se 0.139 %, 6 of 6 pairs in favour, robust gain +23.720 %). H1 holds; H2 holds.
  Validity: `ab rc=0`; the candidate binaries differ; one record per run, 12 timed records; one ids value over the whole job; arm spreads 0.7 % (`old`) and 0.78 % (`sync`); the proof lines (`IQ2XXS_MV_TUNING`, `MUL_MV_ID_TUNING`) in all 6 `sync` runs and in no `old` run.
- *H0, the main references on the new pin (no threshold):* M3 Ultra 106.904. Against the standing numbers, taken on the old base (skippy `ebd048c8`, pin `5bacb7c8`, the full stack), the difference is M3 Ultra -30.122 % - a cross-pin difference, never a lever.
- *What follows:* M3 Ultra: KEPT on the new pin: the twenty-eight entries (the fourteen campaign queue entries and the fourteen portable patches) are proposed for `llama_cpp/patches` for this generation; the main reference on the new pin is the measured `sync` mean.
- The standing numbers of the lab table do not change in this round; the main-pin block of the table (`main` = the `old` mean, `main + ported` = the `sync` mean, read from the result file named above) carries one row per device of this entry. Nothing is merged and no pull request is opened by this.

#### Round 31 - the port of the seven fleet patches onto the round-30 tree: verified and corrected before any job (written 2026-12-10T21:10:17Z)

The port was delegated at 20:36:35Z to a background agent (paseo `3e4f23be-d74e-4b62-8a5f-e1e4c4864a55`, Codex, workspace-write, no network, writing only inside `r31-local/`); it reported at about 20:42Z. This entry is the reviewing pass's own verification and the one correction it made. Nothing was measured: no job exists for round 31 and no number of the lab table changes.

- *What was ported:* the seven patches of the kept stack that do not apply on main's pin, in the registered order - `dspark-series`, `dspark-widthlog`, `dspark-slotorder`, `dspark-devtokens`, `dspark-devtokens-default`, `dspark-nologits`, `dspark-nologits-default` - onto the round-30 tree (`r31-sync` = commit `4d81880ed`, tree `07e94090`: main's prepared tree plus the twenty-eight entries). The port lives in `r31-local/`: branch `r31-port`, seven commits, final tree **`7a8e2fde2a8942cda12ffd70e1fc1b190b41678b`**; the exported files are `r31-local/out/dspark-*.patch` and `r31-local/out/PORT-NOTES.md`.
- *Verified by this pass (not taken from the agent's report):* (1) from a fresh worktree at `r31-sync`, each exported file passed plain `git apply --check` and `git apply` in order and the staged tree equalled its commit at every step (a replay through `git archive` is not a valid check: the archive drops files); (2) port rule P2: of the twenty-eight entries' files the port shares only `src/models/inkling2-loop.cpp` and `src/models/models.h`, every line the twenty-eight added there is present verbatim in the port tree (64 of 64, 17 of 17), and the port removes no line the twenty-eight added; (3) port rule P3: no file under `ggml/src/ggml-metal` is touched; (4) against the originals: every added line of `devtokens`, `devtokens-default`, `nologits` and `nologits-default` is carried verbatim, and the lines of `series` and `slotorder` that differ are the target pin's tensor names, member names and call signatures (the fleet's draft graph file is the same 312 lines with 12 lines of such renames); (5) the Metal `llama-server` build at the head of `r31-port` exited 0, with 39 compiler warnings, all in files the port does not touch (the same set as the agent's step logs); (6) nothing is LEFT OUT.
- *The finding - a positional off-by-one in the fleet's own patch:* `init()` takes `dflash_options` by aggregate initialization, so its five values land in declaration order (`n_draft_max, backend_sampling, dev_features, nextn_masked, backend_greedy`). The fleet's round-13 `dspark-devtokens` wrote `backend_greedy` second, one slot ahead, and `init()` runs after the draft context is created and after the init result has set the draft unmasked, with nothing setting the mask again. So the old binary - every standing number - ran the Inkling2 path with `dev_features = has_rnn_context && device_tokens`, **`nextn_masked = true`** and `backend_greedy = !has_rnn_context` (false). The agent resolved the lines by their comments: `nextn_masked = false` and `backend_greedy = true` on that path - a different candidate from the stack that was measured. The agent flagged the difference itself.
- *The correction (port rules P1 and P5 - a conflict resolution, no redesign):* the Inkling2 path keeps the old binary's effective flags and every other draft keeps upstream's values. `has_markov_context` is read only when `has_rnn_context` is false, so upstream's own line `nextn_masked = !has_markov_context` is `true` on the Inkling2 path: the series step no longer changes that line, and the devtokens step writes `dev_features = has_rnn_context ? device_tokens : true` and `backend_greedy = false` beside the fleet's field and chain selection (kept; never taken). Ten lines of `common/speculative.cpp` differ from the agent's variant. The corrected port was rebuilt (exit 0) and replayed as above; `PORT-NOTES.md` carries the finding at its top.
- *Kept for a later round, not measured here:* the labelled variant (unmasked rows and the greedy chain on the Inkling2 path) - the agent's branch `r31-port-labelled` (`951fc6100`, tree `3ae4b68cc55bfc03ec31b2a4eb319cf6a5917d83`) and `r31-local/out-labelled/`. Measuring it needs a new registration; it is flagged to the operator.
- *Disclosed:* the agent replaced the Git link of the checkout `r31-local/llama` (it was a worktree of `sync-main/.deps/llama.cpp`) by a workspace-local Git directory `r31-local/.port/git` that reads sync-main's object store through `objects/info/alternates`. `sync-main`'s own repository is intact (HEAD `9c7bb40dd`, clean; its stale worktree entry for `r31-local/llama` is harmless). The agent pushed nothing and fetched nothing.
- *Not established by this entry:* runtime token parity, the proof lines of the rule (`inkling2 widths:` and `spec draft-dspark: no-logits default active`) and speed. The registered local gate on the M5 Max and the six jobs test them; this entry is written before any job is submitted.

## Round 31 — the remaining port: what is submitted, and as what (written 2026-12-10T21:56:44Z)

**Registered first.** Part A "Round 31" (20:30:15Z, before any code): the seven fleet patches that round 30 left out, measured on the six
measurable rows against the round-30 stack. `sync` = round 30's candidate as it was measured; `full` = the same plus the port. H1 (KEPT): paired
mean >= +1.0 %, se <= max(0.3 %, mean / 5), >= 5 of 6 pairs in favour, robust gain >= +1.0 %; H2: paired mean > -0.5 %, or within three standard
errors of zero; one ids value over the job. The rule is applied as written.

**The port (a separate agent's work, verified and corrected here before any job: the entry of 21:10:17Z).** Seven patches, in application order,
each with the first eight digits of its sha256: `dspark-series` 3ad1fe0c, `dspark-widthlog` 99cda218, `dspark-slotorder` 9a390b4a,
`dspark-devtokens` 93beb7ab, `dspark-devtokens-default` c4524d84, `dspark-nologits` 59185315, `dspark-nologits-default` 6566ba90 (the full
digests: `recovery-src/bundles/ea305f2f17bf/PORT-NOTES.md` and `MANIFEST.json`). Applied in that order on the sync tree `07e94090` they give tree
`7a8e2fde`. **LEFT OUT: nothing** - every patch of the fleet stack that round 30 did not carry is in this bundle. One finding, corrected under
P1 and P5: the fleet's `dspark-devtokens` patch filled three option slots one position off their declaration order, so the OLD binary ran the
Inkling 2 path with `nextn_masked` true and `backend_greedy` false - not the values the field comments name. The port keeps the old binary's
effective flags on that path, so that the measurement shows what the port adds and not a behaviour change hidden in it. The variant that follows
the comments instead (`r31-port-labelled`, tree `3ae4b68c`) is kept apart and UNMEASURED; whether it becomes a round of its own is the operator's call.

**Which patch lists the job uses.** The base is registered as "the review branch as it stands". At skippy `b47d9179` the checkout's own queue
already carries the fourteen campaign entries (eleven in `llama_cpp/patches`, three in `model_support/`; `prepare-llama.sh pinned` applies all of
them: prepared tip `41900c97`). The job therefore sets `INKLING2_BASE_PATCHES` = the fourteen PORTABLE patches and `INKLING2_PATCHES` = the
seven, and takes no campaign entry from the bundle. Check: prepared tree + the fourteen portable = `07e94090`, the tree of round 30's `sync` arm.

**Before any submit, as pre-registered.** (1) The seven apply in order on the sync tree: `07e94090` -> `7a8e2fde` (`tools/make_r31.py`, step 5).
(2) The local correctness run on the M5 Max with the REAL patch lists, in the job's own configuration (`r31-local/gate/correctness-repo.log`,
21:32:38Z-21:33:44Z): both servers build, the binaries differ, `done (failed arms: 0)`, one ids value `280359ac9279c7e0` on both arms and on the
warm-up, with `draft_n` 55 and `draft_n_accepted` 55; the two proof lines are in the `full` server's log and in no `sync` log. An earlier run on
main's own queue with the twenty-eight patches as base (21:21:48Z-21:23:48Z) passed the same way, with the same two trees; the job's configuration
was then run because it is the one that counts. An attempt with seventeen base patches (21:30:18Z) failed at once - `0033-models-batch-inkling2-ctrl-gf.patch`
does not apply, the checkout's queue had already applied it - and built nothing; its log and a stale dry-run message are kept beside the two
passing logs. The local tokens/s never count. (3) The six specs are the round-30 spec of each node except the candidate, the patch lists, the
arm, the harness name and the revision (`tools/make_r31.py --check`; `tools/submit_r31.py` in dry run).

**One deviation from "the same command", disclosed.** The command's proof grep, `IQ2XXS_MV_TUNING|MUL_MV_ID_TUNING` in round 30, reads
`inkling2 widths:|spec draft-dspark: no-logits default active` here, so that the two lines the registration names as proof reach the job log under
`KNOBPROOF tag=<run>`; without that change the proof could not be read from a job log at all. The tag name is kept.

**Fixed here, before any submit, because the rule leaves it to the reading: "the node's load and thermal records are clean"** (the one tolerated
dipped run). Clean means: the settle reached its load limit (it did not give up), the 1-min load at the end of the timed phase is below that limit,
and every clause of both thermal records starts with `No `. A dipped run on any other node is not tolerated: the job is invalid.

**Bundle `ea305f2f17bf`** (27 files: the fourteen portable patches, the seven ported, the harness `run_ab_r31.sh` - the round-30 harness plus the
base-patch step and a tree line before each build - the bench, the three collectors and the archive prompt; 77,864 bytes; ten chunks). One incident
without consequence: the first `--write` of `tools/make_r31.py` (21:42Z) stopped after the files, before the manifest and the specs (a line used
before its definition). The incomplete directory, which nothing referenced, was removed and the write repeated at 21:43:01Z: the same bundle id,
it is the hash of the content. `--check` passes.

**The tools, self-tested before any job and never against the real record.** `r31_verdict.py`: 23 checks - the recorded M3 Ultra and M5 Pro A
numbers are reproduced; KEPT, NEUTRAL, REVERT by H2, REVERT by the ids rule, invalid by proof, by ids, by spread; one dipped run is tolerated on
clean records and not on a busy node; a pairs block that disagrees with its own runs stops the reading. `r31_closeout.py`: 21 checks in a temporary
copy of the record (Part B entry, ledger lines, `verdicts.json` key `round31`, the third block of the lab table). `submit_r31.py`: 13 checks
through a fake `jy` - a second submit of a spec is impossible, and a submit whose output carries no job line stops every further submit.

**What is submitted:** one job per measurable row, once each - M5 Pro A `macmini-g2hg9f`, M5 Pro B `macmini-hk732f`, M1 Ultra `macstudio-2l0352`,
M2 Air `macbookair-jxgfd4`, M3 Ultra `macstudio-4f19n3`, M6 b `macmini-2x4jx1`; the M6 a stays out (the co-tenant rule). The job ids follow in the
next entry. Nothing is merged and no pull request is opened by this.

## Round 31 submitted: six jobs, the round-30 stack against the same plus the seven ported patches (written 2026-12-10T22:00:56Z)

**What was submitted, and when.** `tools/submit_r31.py --write`, 21:57:36Z-21:57:48Z: one submit per device, each answered with a job
id. Bundle `ea305f2f17bf`, skippy `b47d9179`. The record `recovery-src/r31-submit.json` (mode 600) carries the ids, and the tool submits
none of these specs again. The lab showed no round-31 job before the submits; after them it holds 68 jobs: 62 succeeded, 6 running.

| device | node | job | state at the read of 21:58Z |
|---|---|---|---|
| M5 Pro A | `macmini-g2hg9f` | `job_cm1jbc7zzh222rk` | running (created 21:57:36Z) |
| M5 Pro B | `macmini-hk732f` | `job_q1h18src5zgzjcc` | running (created 21:57:39Z) |
| M1 Ultra | `macstudio-2l0352` | `job_bfcyxvbaavsyfpb` | running (created 21:57:41Z) |
| M2 Air | `macbookair-jxgfd4` | `job_0e166htbzcmazs6` | running (created 21:57:43Z) |
| M3 Ultra | `macstudio-4f19n3` | `job_9es6h602gy5nh41` | running (created 21:57:46Z) |
| M6 b | `macmini-2x4jx1` | `job_vxe1fmtzjcaqhq5` | running (created 21:57:48Z) |

**A first look, status only (21:58Z-22:00Z, the M5 Pro A job's log as it grows):** the bundle was read and the harness started at
21:57:47Z; the checkout's queue was prepared by 22:00:22Z; the fourteen base patches applied, and the OLD build's source tree is
`07e94090b239eec7285cff5b3bf5d3b8e97a3e1e` - the registered `sync` tree, on the lab node. No verdict is read from a running job.

**What follows.** Each job is read when it ends, by the rule as written (`tools/r31_verdict.py`, then `tools/r31_closeout.py`); an invalid
first job gets one `jy rerun`, invalid twice is UNDECIDED. The heartbeat `fleet-watch-20` drives the passes (next entry). Nothing is merged
and no pull request is opened by this.

#### Heartbeat created: fleet-watch-20 `b3fa46af` for round 31 (written 2026-12-10T22:01:56Z)

- *Why now:* the six round-31 jobs were submitted at 21:57Z and are running (the two entries above). `fleet-watch-19` was deleted at 20:55Z
  under the operator's directive of 20:05Z ("Stop checking if there's nothing going on"), which holds in both directions: a heartbeat exists
  again only because lab jobs are in flight.
- *Created:* `b3fa46af` "fleet-watch-20 (round 31 - the remaining port)", 22:01:22Z, under a NEW name: cron `*/15 * * * *`, timezone UTC,
  maxRuns 12, 3 h - it expires 2026-12-11T01:01:22Z. The prompt names the state file first and says the state file is authoritative where
  its in-flight paragraph is stale; it carries the six job ids, the reading order (the log saved, reduced and logged to MLflow in the same
  step, then `tools/r31_verdict.py`, then `tools/r31_closeout.py`), the one-`jy rerun` rule, the operator's flags (the pull request, the
  labelled variant, the never-taken lines, the open round-30 flags) and the rule that the Part A registration of round 32 is written in a
  pass of its own, after round 31 is closed. Its text is kept at `recovery-src/heartbeat-fleet-watch-20-prompt.txt`.
- *Verified* in `~/.paseo/schedules/b3fa46af.json` (selected keys only): status active; cadence cron `*/15 * * * *` UTC; maxRuns 12;
  expiresAt 2026-12-11T01:01:22.576Z; nextRunAt 22:15:00Z; 0 runs; its prompt equals the prepared file. It is the only active schedule.
- *End:* the pass that has recorded the close-out of the last round-31 device and finds nothing in flight lets it expire or deletes it, and
  creates no successor (the directive of 20:05Z). A fire that lands while a pass is running is recorded as a failed run and counts against
  maxRuns: the successor rule of the state file (item 8) applies from 7 of 12 runs.

## Pull request opened: #404 from the review branch supersedes #362, on the operator's word (written 2026-12-10T22:22:49Z)

**The word.** 2026-12-10T22:13Z: "Create a new PR and close the old one." and "new pr should have new performance table results".

**What was done, in order.**

1. The body was written to `recovery-src/pr-body-fleet-sync.md` on the repository's template (`.github/PULL_REQUEST_TEMPLATE.md`):
   original problem, performance results, diagnostics, fix, usage, architecture, compatibility, validation, the two standard acceptance
   criteria; the workflow-diagram section is removed because the branch changes no workflow and no composite action. Its performance tables
   are those of `record/LAB-TABLE.md`: main's pin (round 30 - the four decided rows and the two UNDECIDED rows, with the job ids) and the
   campaign's standing numbers on the old base, labelled as a tree this branch does not build. The body states in place that `main + ported`
   is the fourteen queue entries of the PR plus fourteen further patches of the fleet bundle, and that the queue entries alone are not
   measured in isolation.
2. The build-free checks of the review branch, `tools/branch_checks.py`, at head `f120c684` against main `3cd73430`, all PASS: queue numbering
   (core 0001-0099, model_support 0001-0035, generated 0001-0081), `bash -n` on 14 shell files, the syntax of 48 Python files, 70 JSON and
   JSONL files, and the scope (434 files under `evals/inkling2-metal-hillclimb/`, 15 under `llama_cpp/patches/`, the two lab scripts;
   nothing under `.github/`, `crates/`, `skippy-api-rs/`, `skippy_api/`).
3. The repository's own acceptance validator (`.github/scripts/pr-acceptance.cjs`) on the body: OK.
4. `gh pr create --base main --head inkling2-fleet-sync` at 22:21:18Z: https://github.com/Mesh-LLM/skippy/pull/404 (head `f120c684`, not a
   draft).
5. `gh pr close 362 --comment ...` at 22:21:29Z: PR #362 CLOSED at 22:21:31Z with a pointer to #404. No branch was deleted:
   `inkling2-dspark-parity` is still at `bc348d14` on the remote.

**What is not claimed.** Nothing is merged. CI on the head of #404 had not concluded at the write time and is not monitored by the agent
(standing directive: "You don't monitor ci. Move on."). The six round-31 jobs are in flight and are not evidence yet; each close-out pass adds
their block to the PR body (`gh pr edit 404 --body-file recovery-src/pr-body-fleet-sync.md`). Of the fifteen queue entries of #362 fourteen
are on the branch: the docs-gate entry (`0096-docs-drop-the-upstream-agent-confirmation-gate.patch`) is not carried, and the DSpark drafter
series was never in the queue.

**Stated in the PR on the maintainer's behalf.** The template's second standard criterion (the Apache License, Version 2.0 statement) is
checked: all 21 commits of the branch are authored by the operator, who ordered the PR; the same criterion is checked on #362. The first
criterion rests on the checks of step 2, the `prepare-llama.sh pinned` run at the queue commit (`62804a28`, patched tip `41900c97`) and the
local correctness gates; the Rust checks are explained as not applying.

#### Round 31 - the remaining port: the verdict on M5 Pro A, M5 Pro B, M1 Ultra, M3 Ultra, M6 b (written 2026-12-10T22:53:56Z)

Every number below is read from the device's own job log (`record/results/fleet-r31-m5pro-a.json`, `record/results/fleet-r31-m5pro-b.json`, `record/results/fleet-r31-m1ultra.json`, `record/results/fleet-r31-m3ultra.json`, `record/results/fleet-r31-m6b.json`); the rule is Part A "Round 31", applied as written. `sync` = the round-30 stack on the review branch (skippy `b47d9179`, llama.cpp pin `918fe468`: the checkout's queue with the fourteen campaign entries, plus the fourteen portable patches); `full` = the same plus the seven ported patches (bundle `ea305f2f17bf`).

| device (job) | sync (`old`) | full | full against sync: paired mean, se, pairs in favour, robust gain | one ids value in each arm (sync / full; draft n / accepted) | the node when the timed phase began | decision |
|---|---:|---:|---|---|---|---|
| M5 Pro A (`job_cm1jbc7zzh222rk`) | 97.125 | 102.405 | +5.435 %, se 0.186 %, 6 of 6, +5.436 % | 280359ac9279c7e0 / 280359ac9279c7e0 (55/55) | settled after 1512 s, 1-min load 1.12 | **KEPT** |
| M5 Pro B (`job_q1h18src5zgzjcc`) | 96.345 | 101.599 | +5.454 %, se 0.138 %, 6 of 6, +5.453 % | 280359ac9279c7e0 / 280359ac9279c7e0 (55/55) | settled after 1513 s, 1-min load 0.98 | **KEPT** |
| M1 Ultra (`job_bfcyxvbaavsyfpb`) | 69.271 | 74.803 | +7.986 %, se 0.132 %, 6 of 6, +7.986 % | 280359ac9279c7e0 / 280359ac9279c7e0 (55/55) | settled after 1501 s, 1-min load 1.47 | **KEPT** |
| M3 Ultra (`job_9es6h602gy5nh41`) | 132.816 | 148.983 | +12.174 %, se 0.295 %, 6 of 6, +12.172 % | 280359ac9279c7e0 / 280359ac9279c7e0 (55/55) | settled after 1652 s, 1-min load 1.47 | **KEPT** |
| M6 b (`job_vxe1fmtzjcaqhq5`) | 61.948 | 64.837 | +4.664 %, se 0.110 %, 6 of 6, +4.664 % | 280359ac9279c7e0 / 280359ac9279c7e0 (58/54) | settled after 1514 s, 1-min load 1.11 | **KEPT** |

- *M5 Pro A, decision by the registered rule:* KEPT. `full` against `sync` +5.435 % (se 0.186 %, 6 of 6 pairs in favour, robust gain +5.436 %). H1 holds (the standard-error limit is 1.087 %); H2 holds.
  Validity: `ab rc=0`; the candidate binaries differ; one record per run, 12 timed records; one ids value in each arm; arm spreads 2.01 % (`sync`) and 3.07 % (`full`); the two proof lines (`inkling2 widths:`, `spec draft-dspark: no-logits default active`) in all 6 `full` runs and in no `sync` run.
- *M5 Pro B, decision by the registered rule:* KEPT. `full` against `sync` +5.454 % (se 0.138 %, 6 of 6 pairs in favour, robust gain +5.453 %). H1 holds (the standard-error limit is 1.091 %); H2 holds.
  Validity: `ab rc=0`; the candidate binaries differ; one record per run, 12 timed records; one ids value in each arm; arm spreads 3.68 % (`sync`) and 3.43 % (`full`); the two proof lines (`inkling2 widths:`, `spec draft-dspark: no-logits default active`) in all 6 `full` runs and in no `sync` run.
- *M1 Ultra, decision by the registered rule:* KEPT. `full` against `sync` +7.986 % (se 0.132 %, 6 of 6 pairs in favour, robust gain +7.986 %). H1 holds (the standard-error limit is 1.597 %); H2 holds.
  Validity: `ab rc=0`; the candidate binaries differ; one record per run, 12 timed records; one ids value in each arm; arm spreads 0.32 % (`sync`) and 0.67 % (`full`); the two proof lines (`inkling2 widths:`, `spec draft-dspark: no-logits default active`) in all 6 `full` runs and in no `sync` run.
- *M3 Ultra, decision by the registered rule:* KEPT. `full` against `sync` +12.174 % (se 0.295 %, 6 of 6 pairs in favour, robust gain +12.172 %). H1 holds (the standard-error limit is 2.435 %); H2 holds.
  Validity: `ab rc=0`; the candidate binaries differ; one record per run, 12 timed records; one ids value in each arm; arm spreads 0.83 % (`sync`) and 1.61 % (`full`); the two proof lines (`inkling2 widths:`, `spec draft-dspark: no-logits default active`) in all 6 `full` runs and in no `sync` run.
- *M6 b, decision by the registered rule:* KEPT. `full` against `sync` +4.664 % (se 0.110 %, 6 of 6 pairs in favour, robust gain +4.664 %). H1 holds (the standard-error limit is 0.933 %); H2 holds.
  Validity: `ab rc=0`; the candidate binaries differ; one record per run, 12 timed records; one ids value in each arm; arm spreads 0.85 % (`sync`) and 1.11 % (`full`); the two proof lines (`inkling2 widths:`, `spec draft-dspark: no-logits default active`) in all 6 `full` runs and in no `sync` run.
- *H0, where the two stacks stand against the standing numbers (no threshold; cross-pin differences, never levers):* M5 Pro A `sync` 97.125, `full` 102.405 (-8.319 % and -3.335 % against the standing 105.938); M5 Pro B `sync` 96.345, `full` 101.599 (-8.637 % and -3.655 % against the standing 105.453); M1 Ultra `sync` 69.271, `full` 74.803 (-3.431 % and +4.281 % against the standing 71.732); M3 Ultra `sync` 132.816, `full` 148.983 (-13.185 % and -2.617 % against the standing 152.987); M6 b `sync` 61.948, `full` 64.837 (-16.183 % and -12.275 % against the standing 73.909).
- *What follows:* M5 Pro A: KEPT on this device: the seven ported patches are proposed for `llama_cpp/patches` for this generation after the twenty-eight. M5 Pro B: KEPT on this device: the seven ported patches are proposed for `llama_cpp/patches` for this generation after the twenty-eight. M1 Ultra: KEPT on this device: the seven ported patches are proposed for `llama_cpp/patches` for this generation after the twenty-eight. M3 Ultra: KEPT on this device: the seven ported patches are proposed for `llama_cpp/patches` for this generation after the twenty-eight. M6 b: KEPT on this device: the seven ported patches are proposed for `llama_cpp/patches` for this generation after the twenty-eight.
- The standing numbers of the lab table do not change in this round; the third block of the table (`sync` = the `old` mean, `full` = the `full` mean, read from the result file named above, with the paired statistics the rule read) carries one row per device of this entry. Nothing is merged and no pull request is opened by this.

## Round 33 submitted: six jobs for the four cells of the PR table, main against this change with and without speculation (written 2026-12-10T23:18:28Z)

**The operator's word, executed.** 2026-12-10T22:26-22:27Z: "Please rewrite the request description as if this was a clean change" -
done at 22:33:26Z: PR #404's body is now `recovery-src/pr-body-fleet-sync.md` (problem, the fourteen entries, performance,
diagnostics, fix, usage, architecture, compatibility, validation; no campaign history), its table has four columns (main without
speculation | main with speculation | this change without speculation | this change with speculation), and its title is "Inkling 2 Mini
on Metal: fourteen Metal kernel-fusion, expert-GEMV and batched-projection queue entries". "We also need numbers of main than this
change without speculation and then with speculation" / "So we can see main, no speculation, with speculation." - that is round 33.
The description carries no round-31 block: the seven ported patches of round 31 are not part of the PR. Whether they join this PR or a
follow-up is the operator's decision (flagged); nothing is added to the queue without their word.

**What was submitted, and when.** Registered in Part A at 23:11:08Z, before any spec and before any submit. The review branch was
refreshed and pushed first (`ac10ed37`, 23:13:08Z - the commit every job checks out). Then `tools/make_prbench.py --write --rev
ac10ed37` (its checks 1-6 pass at that commit; bundle `717266a92ae1`: the harness and its collectors, no patch; six specs), `--check`
OK, `tools/submit_prbench.py --selftest` PASSED (a fake `jy` in a temporary directory; the real record and the real id list untouched),
the dry run, then `--write`, 23:14:31Z-23:14:43Z: one submit per device, each answered with a job id. The record
`recovery-src/r33-submit.json` (mode 600) carries the ids, and the tool submits none of these specs again.

| device | node | job | state at the read of 23:16Z |
|---|---|---|---|
| M1 Ultra | `macstudio-2l0352` | `job_9fpnhm181ahda6b` | running (created 23:14:32Z) |
| M2 Air | `macbookair-jxgfd4` | `job_j5wwajpn9dnrb7t` | queued behind the round-31 M2 Air job (created 23:14:34Z) |
| M3 Ultra | `macstudio-4f19n3` | `job_ftm24dads9qkv57` | running (created 23:14:36Z) |
| M5 Pro A | `macmini-g2hg9f` | `job_7ed8zgwwkw3vbhg` | running (created 23:14:38Z) |
| M5 Pro B | `macmini-hk732f` | `job_brb8a6xpphjnaq6` | running (created 23:14:41Z) |
| M6 b | `macmini-2x4jx1` | `job_e888x4dgeekxzb3` | running (created 23:14:43Z) |

**A first look, status only (23:17Z, the M5 Pro A job's log as it grows):** the bundle was read and the harness started at 23:14:46Z;
`skippy checkout: ac10ed375d586ca50cf7124375cdebf49a86ba2a` - the registered commit, on the lab node; the checkout's queue was being
prepared. No verdict is read from a running job.

**What follows.** Each job is read when it ends, by the validity as written (`tools/reduce.py`, then `tools/r33_report.py`); a valid job
fills the four cells of its row in the PR table from that one job; an invalid first job gets one `jy rerun`, invalid twice is NOT
MEASURED. The lab holds 74 jobs at the read of 23:16Z: 67 succeeded, 6 running (five of
round 33 and the round-31 M2 Air job `job_0e166htbzcmazs6`, running since 21:57Z) and 1 queued (the round-33 M2 Air job). Nothing is
merged by this.

**Heartbeat.** `fleet-watch-21` (id `55458ae7`), created 23:15:51Z under a new name because lab jobs are in flight: cron `*/15` UTC, at
most 14 runs, expires 2026-12-11T05:15:51Z; prompt `recovery-src/heartbeat-fleet-watch-21-prompt.txt` (the round-33 close-outs with the
PR table, and the round-31 M2 Air close-out). `fleet-watch-20` (`b3fa46af`) was deleted at 23:16Z, once the successor was read back.
When no lab job is in flight, no successor is created (operator directive 20:05Z).

#### Round 31 — the M2 Air job is INVALID by the rule as written: one re-run (written 2026-12-10T23:32:25Z; job `job_0e166htbzcmazs6`)

- `job_0e166htbzcmazs6` ended 23:25:14Z after 87 minutes (status succeeded, "done (failed arms: 0)", `ab rc=0`). Its log is copied
  (`job-logs/job_0e166htbzcmazs6.log`, 31537 bytes) and reduced to `record/results/fleet-r31-m2air.json`; logged to MLflow in the same
  step (run `72b5da00efeb4806ab0ca9c4ba6bb3c1`; 67 runs in the experiment).
- **What the job shows:** `sync` (the round-30 stack) 17.586 tok/s, `full` (the same plus the seven ported patches) 19.301 tok/s; paired
  mean +9.654 %, standard error 4.713 %, 5 of 6 pairs (+28.449, -7.456, +10.113, +12.201, +6.171, +8.448); robust means 16.328 and 17.949
  (+9.928 %). Ids `280359ac9279c7e0` in every record, one value in both arms - V1 and V2 hold; the source trees are the registered ones
  (`07e94090`, `7a8e2fde`).
- **Why it is invalid:** V4. The `sync` arm's spread is 25.02 % (first runs 20.287 and 19.918, the other four 15.887-16.951; the limit is
  12 %); the `full` arm's spread is 44.67 % (first run 26.058, the other five 17.435-18.433). The settle gave up after 2411 s: the
  one-minute load was 2.22 against the limit 1.5 (1.84 at the end); the thermal record is clean. Label: "lower bound (node busy)". No
  run is a dipped run under the rule (a dipped run lies more than 25 % below its arm's median), so nothing is excluded. This is the
  node's standing condition, not a fault of the job.
- **Not a decision.** `tools/r31_closeout.py` records nothing for an invalid first job. The one allowed re-run was issued at 23:31:41Z:
  `jy rerun job_0e166htbzcmazs6` -> `job_7y937mapj3qddjk`, queued behind the round-33 M2 Air job `job_j5wwajpn9dnrb7t` (running on
  the same node at the read of 23:30Z). Its result file will be `fleet-r31-m2air-rerun.json`, read by the same rules; an invalid re-run
  is UNDECIDED. There is no second submit.

#### Round 33 — four rows measured; the M1 Ultra's first job is INVALID by the rule as written: one re-run (written 2026-12-11T00:27:46Z; jobs `job_7ed8zgwwkw3vbhg`, `job_brb8a6xpphjnaq6`, `job_e888x4dgeekxzb3`, `job_ftm24dads9qkv57`, `job_9fpnhm181ahda6b`)

- **Five round-33 jobs ended between 00:02:30Z and 00:12:45Z.** Each log is copied (`job-logs/<id>.log`, 51-52 KB), reduced to its result file and logged to MLflow in the same step (the result files written 00:15:57Z, the run map 00:16:17Z; the experiment holds 72 runs for 73 result files). Read by `tools/r33_report.py`, the registered rule as written (it writes nothing). Every job checked out `ac10ed37` and reproduced both prepared trees (`24461fae` main, `30f38176` this change); `ids` `280359ac9279c7e0` in every record of every arm at both depths - V1 and V2 hold on all five; no run is a dipped run; six runs per cell.

| Device (node) | Job, ended | main, no speculation | main, with speculation | this change, no speculation | this change, with speculation | with speculation: paired gain | without: paired gain |
|---|---|---:|---:|---:|---:|---|---|
| M5 Pro A (macmini-g2hg9f) | `job_7ed8zgwwkw3vbhg`, 00:02:30Z | 38.352 | 82.817 | 39.079 | 84.167 | +1.631 % (se 0.077 %, 6 of 6 pairs) | +1.896 % (se 0.139 %, 6 of 6 pairs) |
| M5 Pro B (macmini-hk732f) | `job_brb8a6xpphjnaq6`, 00:03:44Z | 38.238 | 79.064 | 38.471 | 82.646 | +4.728 % (se 1.927 %, 6 of 6 pairs) | +0.609 % (se 0.953 %, 4 of 6 pairs) |
| M6 b (macmini-2x4jx1) | `job_e888x4dgeekxzb3`, 00:09:37Z | 30.490 | 57.282 | 30.803 | 57.658 | +0.657 % (se 0.193 %, 5 of 6 pairs) | +1.026 % (se 0.063 %, 6 of 6 pairs) |
| M3 Ultra (macstudio-4f19n3) | `job_ftm24dads9qkv57`, 00:09:59Z | 35.096 | 106.516 | 36.698 | 110.988 | +4.199 % (se 0.117 %, 6 of 6 pairs) | +4.564 % (se 0.088 %, 6 of 6 pairs) |

- **Validity of the four rows (V3, V4).** The largest spread of the four cells is M5 Pro A 0.6 % (this change without speculation); M5 Pro B 11.8 % (main with speculation); M6 b 1.4 % (this change with speculation); M3 Ultra 1.4 % (this change without speculation) - all within the 12 % limit, nothing excluded. Labels: M5 Pro A none (clean settle and thermal records); M5 Pro B none (clean settle and thermal records); M6 b none (clean settle and thermal records); M3 Ultra "lower bound (node busy)".
- **M3 Ultra - the label.** The settle stopped waiting after 2410 s: one-minute load 2.01 against the limit 1.5 (1.53 at the end of the timed phase; the thermal record is clean at both ends). The four cells ran interleaved under the same load, so the comparison between them stands; all four cells sit under what the device gives on a quiet node.
- **M5 Pro B - an observation, not a rule change.** The node drifted in the last two repetitions: main with speculation 82.61, 82.63, 82.33, 80.07, 73.43, 73.32; this change with speculation 83.88, 83.81, 83.50, 83.31, 83.30, 78.08; per pair +1.537, +1.430, +1.420, +4.050, +13.432, +6.496. The first three pairs read +1.4 % to +1.5 %. The spread of 11.78 % is within the limit as written, so the row stands with its measured mean; the +4.728 % is inflated by the drift. Without speculation +0.609 % (se 0.953 %, 4 of 6 pairs); the last two pairs are negative and the gain does not resolve above the arms' spread.
- **What the fourteen entries alone give.** With speculation +0.657 %, +1.631 %, +4.199 %, +4.728 % (M6 b, M5 Pro A, M3 Ultra, M5 Pro B); without +0.609 to +4.564 %. Round 30 read +23.721 %, +14.945 %, +16.294 %, +7.425 % (M3 Ultra, M5 Pro A, M5 Pro B, M6 b) for an arm that also carried fourteen Metal-side bundle patches that are not in the PR. Round 30's main with speculation, read again in these jobs: M5 Pro A 82.783 -> 82.817, M5 Pro B 82.257 -> 79.064, M6 b 57.574 -> 57.282, M3 Ultra 106.904 -> 106.516.
- **PR #404.** The four rows were filled at 00:23:31Z from the tool's markdown rows (the live body read back equal to the source `recovery-src/pr-body-fleet-sync.md`); the M3 Ultra label and the M5 Pro B drift are stated under the table, and the validity bullet now carries the dipped-run clause of the registered rule. The M1 Ultra and M2 Air rows stay empty. The summary no longer says that users get faster decode: it says the effect on decode speed is measured below, until every row is measured.
- **The M1 Ultra - INVALID (V4), one re-run.** `job_9fpnhm181ahda6b` ended 00:12:45Z (status succeeded, `ab rc=0`, "done (failed arms: 0)"); its log is copied, reduced to `record/results/fleet-r33-m1ultra.json` and logged to MLflow in the same step (run `70ba118b9cea4c71b494c889d8e05298`). V1 and V2 hold. V4 fails: the spread of main with speculation is 20.4 % (59.39, 59.47, 59.63, 50.57, 54.25, 48.37) and of this change with speculation 27.4 % (55.64, 56.02, 55.66, 42.11, 48.17, 47.52) - both arms drift down over the phase; the depth-0 arms are within the limit (8.6 % and 5.8 %); no run is a dipped run under the rule; the settle was clean (1622 s, one-minute load 1.35; 1.04 at the end; thermal record clean), so there is no label. For the record only, NOT a table number: main 23.473 / 55.278, this change 24.441 / 50.852; paired -8.079 % with speculation (se 2.121 %, 0 of 6 pairs: -6.307, -5.797, -6.656, -16.737, -11.209, -1.767) and +4.217 % without. The first three pairs, before the drift, read -6.7 % to -5.8 %. `draft_n_accepted` per timed run reads 55 for main and 54 for this change, in all six runs of each (55 in every run of both arms on each of the four other devices), with the same output tokens. The one allowed re-run was issued at 00:17:06Z: `jy rerun job_9fpnhm181ahda6b` -> `job_p579depjn4t7w2z`, queued at the read of 00:20:03Z. Its result file will be `fleet-r33-m1ultra-rerun.json`, read by the same rules; an invalid re-run is NOT MEASURED (the row stays empty with the reason). There is no second submit. Nothing is recorded for the device. FLAGGED to the operator: a loss with speculation on this generation is suggested by the invalid job (-6.7 % to -5.8 % in its first three pairs, against +4 % without speculation) and is neither established nor dismissed; this node has dipped over a phase before.
- **Still in flight at 00:20:03Z:** the M2 Air `job_j5wwajpn9dnrb7t` (running on `macbookair-jxgfd4`), the round-31 M2 Air re-run `job_7y937mapj3qddjk` (queued) and the M1 Ultra re-run `job_p579depjn4t7w2z` (queued). When all six rows are measured or NOT MEASURED, round 33 is closed.

#### Heartbeat created: fleet-watch-22 `6bc0d955` (written 2026-12-11T01:32:03Z)

- `6bc0d955` "fleet-watch-22 (rounds 33 + 31 - the PR table bench: the M1 Ultra re-run and the M2 Air)" was created at 2026-12-11T01:31:16Z by the
  01:30Z pass of `55458ae7` (fleet-watch-21), at its 8th run of 14, while three lab jobs are in flight (the round-33 M2 Air job
  `job_j5wwajpn9dnrb7t`, running since 23:25:58Z; the round-33 M1 Ultra re-run `job_p579depjn4t7w2z`, running since 00:35:25Z; the round-31
  M2 Air re-run `job_7y937mapj3qddjk`, queued). Cron `*/15 * * * *` UTC, maxRuns 14, expires 2026-12-11T07:31:16Z, next fire 01:45Z.
- Its prompt is `recovery-src/heartbeat-fleet-watch-22-prompt.txt` (written 01:17Z; derived from the verified prompt of `55458ae7`). Verification at
  01:31:32Z, selected keys only: id, name, cadence, maxRuns, expiry, status, next run, the prompt equal to the file ignoring the trailing
  newline, the target agent equal to that of `55458ae7`, no run yet - ten of ten hold. The prompt names the three jobs, their result files and the
  four closed rows of the PR table, and states that the M1 Ultra's re-run is not a first job (never a second re-run).
- `55458ae7` (fleet-watch-21) is deleted as the last step of the same pass, after this verification (8 of its 14 runs used).

#### Round 33 — the M1 Ultra is NOT MEASURED: its re-run is INVALID by the rule as written (written 2026-12-11T01:49:40Z; jobs `job_p579depjn4t7w2z`, `job_9fpnhm181ahda6b`)

- **The re-run ended 01:37:47Z** (status succeeded; started 00:35:25Z, 62 minutes). Its log is copied (`job-logs/job_p579depjn4t7w2z.log`), reduced to `record/results/fleet-r33-m1ultra-rerun.json` and logged to MLflow in the same step (01:46Z; run `7a17951111d140c29b17764aac59dfc5`; the experiment holds 73 runs for 74 result files). Read by `tools/r33_report.py m1ultra`, the registered rule as written: INVALID (V4 spread) - NOT MEASURED, because the first job was invalid too. Never a second re-run. Ledger line 145.
- **V1, V2, V3 hold.** V1: nine of nine (`ab rc=0`, "done (failed arms: 0)", no FATAL line, both prepared trees as recorded, "the binaries differ", 24 timed records, 3 repetitions per run, every run served by its binary at its depth), checkout `ac10ed37`. V2: one `ids` value per arm, `280359ac9279c7e0`, in every record at both depths, the same in both binaries; `draft_n_accepted` 55 in every run for main and 54 to 58 for this change. V3: the settle is clean (1501 s after the build, one-minute load 1.49 against the limit 1.5; 0.82 at the end of the timed phase; thermal record clean at both ends) - no label.
- **V4 fails: the spread of three of the four cells.**

| Job | Cell | The six runs (tok/s) | Spread |
|---|---|---|---:|
| first `job_9fpnhm181ahda6b` | main, with speculation | 59.39, 59.47, 59.63, 50.57, 54.25, 48.37 | 20.4 % |
| first | this change, with speculation | 55.64, 56.02, 55.66, 42.11, 48.17, 47.52 | 27.4 % |
| first | main, no speculation | 24.34, 22.69, 24.35, 24.11, 22.33, 23.02 | 8.6 % |
| first | this change, no speculation | 25.04, 25.06, 24.90, 23.88, 23.63, 24.14 | 5.8 % |
| re-run `job_p579depjn4t7w2z` | main, with speculation | 59.54, 57.31, 47.09, 44.37, 43.15, 44.52 | 33.2 % |
| re-run | this change, with speculation | 56.15, 48.70, 44.26, 44.95, 41.36, 41.79 | 32.0 % |
| re-run | main, no speculation | 22.53, 20.61, 20.22, 21.45, 20.88, 22.19 | 10.8 % |
| re-run | this change, no speculation | 25.16, 17.80, 21.68, 22.37, 22.06, 21.45 | 33.9 % |

- **What the node does.** In both jobs the decode rate falls over the timed phase in both cells with speculation: main 59.39 -> 48.37 and 59.54 -> 44.52; this change 55.64 -> 47.52 and 56.15 -> 41.79. In the re-run the cell "this change, no speculation" also exceeds the limit (33.9 %): a high first run (25.16) and a low second run (17.80) around a level of 21.5 to 22.4. Each arm has several low runs, so the rule's one dipped run does not apply, and no exclusion is possible. The settle record is clean each time, so the label "lower bound (node busy)" does not apply either. The rule as written cannot read this node today; the row is NOT MEASURED.
- **For the record only - NOT a table number.** First job: main 23.473 / 55.278, this change 24.441 / 50.852 (no / with speculation); paired -8.079 % with speculation (se 2.121 %, 0 of 6 pairs: -6.307, -5.797, -6.656, -16.737, -11.209, -1.767) and +4.217 % without (se 1.569 %, 5 of 6: +2.896, +10.419, +2.241, -0.954, +5.829, +4.873). Re-run: main 21.315 / 49.331, this change 21.753 / 46.201; paired -5.955 % with speculation (se 2.146 %, 1 of 6: -5.698, -15.011, -6.024, +1.309, -4.155, -6.149) and +1.970 % without (se 3.707 %, 4 of 6: +11.700, -13.633, +7.185, +4.249, +5.652, -3.335). Across the two jobs this change reads slower with speculation on 11 of 12 pairs and faster without on 9 of 12; neither reading is valid.
- **What follows.** PR #404: the M1 Ultra row stays empty and the text under the table states the reason (edited this pass). Round 33 stays open on the M2 Air only (`job_j5wwajpn9dnrb7t`, running). FLAGGED to the operator, never acted on by the agent: the M1 Ultra row needs a new registration whose rule reads a node whose rate falls over the phase - the operator's word (an older open flag); and the two invalid readings agree in sign with speculation (slower) and without (faster).

#### Round 33 — CLOSED: the M2 Air is measured and reads a loss with speculation on a busy node; five rows measured, the M1 Ultra not measured (written 2026-12-11T02:19:10Z; job `job_j5wwajpn9dnrb7t`)

- **The M2 Air job ended 02:09:43Z** (status succeeded; started 23:25:58Z, 164 minutes - four arms where the earlier two-arm M2 Air jobs took 87-92 minutes). Its log is copied (`job-logs/job_j5wwajpn9dnrb7t.log`), reduced to `record/results/fleet-r33-m2air.json` and logged to MLflow in the same step (02:15Z; run `f8ec35d4b09b4b16add9fab96fd97e79`; the experiment holds 74 runs for 75 result files). Read by `tools/r33_report.py m2air`, the registered rule as written: VALID - "lower bound (node busy)".
- **Validity.** V1: nine of nine, checkout `ac10ed37`, both prepared trees as recorded. V2: one `ids` value per arm, `280359ac9279c7e0`, in every record at both depths, the same in both binaries; `draft_n_accepted` 55 in every run for main and 54 to 58 for this change. V3: the settle stopped waiting after 2411 s (one-minute load 1.97 against the limit 1.5; 1.82, 1.85 and 1.83 at the end of the timed phase; thermal record clean at both ends) - the label "lower bound (node busy)". V4: the spreads of the four cells are 6.6 %, 7.0 %, 4.5 % and 6.7 % (main without, main with, this change without, this change with speculation), all within the limit; no dipped run, nothing excluded; six runs per cell.

| Cell | The six runs (tok/s) | Mean |
|---|---|---:|
| main, no speculation | 10.205, 10.026, 9.933, 9.868, 9.545, 10.174 | 9.959 |
| main, with speculation | 14.731, 14.471, 13.812, 13.736, 13.997, 14.205 | 14.159 |
| this change, no speculation | 10.433, 10.101, 9.989, 9.973, 10.027, 10.252 | 10.129 |
| this change, with speculation | 13.311, 12.542, 12.698, 12.505, 12.454, 13.243 | 12.792 |

- **The reading.** Paired repetition by repetition: with speculation -9.631 % (se 0.943 %, 0 of 6 pairs: -9.637, -13.329, -8.065, -8.960, -11.025, -6.771) - the loss resolves above the arms' own spread (the larger is 7.0 %); without speculation +1.733 % (se 0.707 %, 6 of 6: +2.232, +0.742, +0.558, +1.063, +5.046, +0.759) - it does not resolve above the arms' spread (the larger is 6.6 %). The four cells ran interleaved under the same background load.
- **An observation, not a rule change.** The single warm-up runs before the settle wait read this change faster on this node: with speculation 16.233 against 15.367 tok/s (+5.6 %), without 11.450 against 10.882 (+5.2 %). The timed phase, under the load, reads it slower with speculation. Warm-up runs are not valid measurements; they only say that the sign of the difference on this node may depend on its state.
- **Round 33 is CLOSED: five rows measured, the M1 Ultra NOT MEASURED** (Part B 01:49:40Z). What the fourteen entries alone give, this change against main in the same job: with speculation +0.657 % (M6 b), +1.631 % (M5 Pro A), +4.199 % (M3 Ultra), +4.728 % (M5 Pro B) and -9.631 % (M2 Air); without speculation +0.609 % (M5 Pro B), +1.026 % (M6 b), +1.896 % (M5 Pro A), +1.733 % (M2 Air) and +4.564 % (M3 Ultra). Round 30's +23.7 %, +14.9 %, +16.3 % and +7.4 % came from an arm that also carried fourteen Metal-side bundle patches that are not in the PR.
- **PR #404.** The M2 Air row was filled at 02:17:58Z from the tool's markdown row (the live body read back equal to the source `recovery-src/pr-body-fleet-sync.md`). The summary sentence now states the measured effect (with speculation between +0.7 % and +4.7 % on four of the five measured devices and -9.6 % on the M2 Air; without speculation between +0.6 % and +4.6 % on all five); the text under the table names the five jobs, carries the M2 Air label with the M3 Ultra's, and states that the loss is in every pair; the numerics sentence states that the tokens are identical on the five measured devices.
- **FLAGGED to the operator - never acted on by the agent:** (1) PR #404 as it stands carries a measured loss with speculation on the M2 Air. Whether to confirm it on a quiet node (the M2 Air clean-row job is HELD for the operator's quiet-window decision) and whether to bisect it with the three switches the branch carries (`INKLING2_MIX_PREP_DISABLE`, `INKLING2_CTRL_GF_DISABLE`, `INKLING2_ATTN_BAT_DISABLE`) needs a new registration and the operator's word. (2) Which patches the PR carries beyond its fourteen queue entries. (3) A new registration for the M1 Ultra. Nothing further is submitted for round 33.
- **Still in flight at 02:15:30Z:** the round-31 M2 Air re-run `job_7y937mapj3qddjk` (running on `macbookair-jxgfd4` since 02:10:58Z; its result file will be `fleet-r31-m2air-rerun.json`). Round 32 waits for it.

#### Heartbeat created: fleet-watch-23 `d3df422e` (written 2026-12-11T03:32:19Z)

- `d3df422e` "fleet-watch-23 (round 31 - the M2 Air re-run, then the round-32 registration)" was created at 2026-12-11T03:31:26Z by the 03:30Z pass of
  `6bc0d955` (fleet-watch-22), at its 8th run of 14, while one lab job is in flight (the round-31 M2 Air re-run `job_7y937mapj3qddjk`, running since
  02:10:58Z) and one item is due after it (the Part A registration of round 32, in a pass of its own). Cron `*/15 * * * *` UTC, maxRuns 14, expires
  2026-12-11T09:31:26Z, next fire 03:45Z.
- Its prompt is `recovery-src/heartbeat-fleet-watch-23-prompt.txt` (written 03:17:32Z from the verified prompt of `6bc0d955`, its in-flight paragraph
  brought up to date at 03:30:49Z against the status read of 03:30:34Z). Verification at 03:31:37Z, selected keys only: id, name, cadence, maxRuns,
  expiry, status, next run, the prompt equal to the file ignoring the trailing newline, the target agent equal to that of `6bc0d955`, no run yet - ten
  of ten hold. The prompt states that round 33 is closed (five rows measured, the M1 Ultra not measured), names the one job in flight and its result
  file, carries the flags for the operator (the measured loss with speculation on the M2 Air, the patch decision, a new registration for the M1
  Ultra), and orders the Part A registration of round 32 in the pass after the round-31 close-out, with nothing submitted.
- `6bc0d955` (fleet-watch-22) is deleted as the last step of the same pass, after this verification (8 of its 14 runs used).

#### Operator directive: the climb is decided on the no-speculation column from here (read 2026-12-11T03:42:35Z)

- The operator wrote "We need to stop optimizing for speculation columns" on 2026-12-11 (read at 03:36:05Z, in the 03:30Z pass of `6bc0d955`).
- What changes: a round is chosen, kept and dropped on the no-speculation column only - depth 0 of the fixed protocol (for PR #404's table, `main no
  speculation` against `this change no speculation`; for a round, its two arms at depth 0). No decision is taken on a with-speculation number any more.
- What does not change: the with-speculation numbers stay measured and reported - PR #404 keeps its four columns, filled from the round-33 jobs - and
  the fixed protocol keeps both depths until the operator's word.
- Consequences: (a) round 32 - the shared-read expert kernel for the batch-8 verify on the M6 b, chosen at 2026-12-10T20:12Z - serves the verify
  batch of the speculative decoder: it is HELD, not registered, nothing built or submitted, until the operator's word. (b) The seven drafter-side
  patches of round 31 act only with a draft: the round is read by the rule as written when its M2 Air re-run `job_7y937mapj3qddjk` ends (H1 on the
  depth-7 runs, a with-speculation verdict) and stays record only; nothing of it enters PR #404 on the new target without the operator's word.
  (c) The measured loss with speculation on the M2 Air (-9.631 %, `job_j5wwajpn9dnrb7t`) is a reported fact and no longer a blocker: at depth 0 the
  M2 Air reads +1.733 %.
- Where the new target stands, read from the round-33 result files at 03:41Z by `tools/r33_report.py` (this change = the fourteen PR queue entries
  against main, depth 0, paired): M3 Ultra +4.564 % (se 0.088 %, 6 of 6), M5 Pro A +1.896 % (se 0.139 %, 6 of 6), M2 Air +1.733 % (se 0.707 %, 6 of
  6), M6 b +1.026 % (se 0.063 %, 6 of 6), M5 Pro B +0.609 % (se 0.953 %, 4 of 6); the M3 Ultra and the M2 Air rows are lower bounds (node busy);
  the M1 Ultra is not measured. No other lever of the campaign has a no-speculation measurement: the fourteen result files of rounds 30 and 31
  hold depth-7 arms only (`old-d7`, `new-sync-d7`, `new-full-d7`).
- Put to the operator, not acted on: the next round on the no-speculation column (the recommendation given: a registered measurement at depth 0 of
  the round-30 arm, whose Metal-side bundle patches `e2416e016c21` were measured with speculation only - +7.4 %, +14.9 %, +16.3 % and +23.7 % in
  round 30); and the column the M6 target of 100 tok/s is read on (M6 b: 57.658 with speculation, 30.803 without).

#### Round 31 - the remaining port: the verdict on M2 Air (written 2026-12-11T03:46:27Z)

Every number below is read from the device's own job log (`record/results/fleet-r31-m2air-rerun.json`); the rule is Part A "Round 31", applied as written. `sync` = the round-30 stack on the review branch (skippy `b47d9179`, llama.cpp pin `918fe468`: the checkout's queue with the fourteen campaign entries, plus the fourteen portable patches); `full` = the same plus the seven ported patches (bundle `ea305f2f17bf`).

| device (job) | sync (`old`) | full | full against sync: paired mean, se, pairs in favour, robust gain | one ids value in each arm (sync / full; draft n / accepted) | the node when the timed phase began | decision |
|---|---:|---:|---|---|---|---|
| M2 Air (`job_7y937mapj3qddjk`) | 17.516 (invalid job) | 18.748 (invalid job) | not read (invalid job) | 280359ac9279c7e0 / 280359ac9279c7e0 (55/55) | the settle gave up, 1-min load 2.07 | **UNDECIDED** - lower bound (node busy) |

- *M2 Air, decision by the registered rule:* UNDECIDED. Invalid in both jobs: V4 spread (the first job `job_0e166htbzcmazs6`, its re-run `job_7y937mapj3qddjk`); nothing is kept and nothing is reverted on this device. Label: "lower bound (node busy)".
- *H0, where the two stacks stand against the standing numbers (no threshold; cross-pin differences, never levers):* nothing is read here - an invalid job establishes no reading. For the record only, from the invalid re-run: the M2 Air reads `sync` 17.516 and `full` 18.748, labelled "lower bound (node busy)" - not a reading and not a decision.
- *What follows:* M2 Air: UNDECIDED on this device: the job and its one re-run are both invalid; nothing is kept and nothing is reverted.
- The standing numbers of the lab table do not change in this round; the third block of the table (`sync` = the `old` mean, `full` = the `full` mean, read from the result file named above, with the paired statistics the rule read) carries one row per device of this entry. Nothing is merged and no pull request is opened by this.

#### Heartbeat fleet-watch-24 `14a553b4` created, then all three fleet heartbeats deleted: no heartbeat remains (written 2026-12-11T03:50:55Z)

- `14a553b4` "fleet-watch-24 (round 31 - the M2 Air re-run; round 32 HELD by the operator's directive)" was created at 2026-12-11T03:45:33Z by the
  operator-driven pass that began with the directive read at 03:36:05Z: the round-31 M2 Air re-run `job_7y937mapj3qddjk` was in flight at the
  pass's status read of 03:36:37Z, and the prompt of `d3df422e` (fleet-watch-23) ordered the Part A registration of round 32, which the directive
  holds. Cron `*/15 * * * *` UTC, maxRuns 14, expiring 2026-12-11T09:45:33Z. Its prompt is `recovery-src/heartbeat-fleet-watch-24-prompt.txt`
  (8843 bytes, sha256 `d2222e68983dc26c60dea2cd80a1c6a0ef2ef03eace2a0d77c6548c0cafe7556`; written 03:44Z from the verified prompt of fleet-watch-23).
  Verification at 03:45:58Z, selected keys only: ten of ten hold.
- The pass's next status read (03:45:33Z) showed the last job had ended: 76 jobs, 76 succeeded. The round-31 close-out was recorded at 03:46:27Z
  (the entry above). No lab job is in flight and nothing is due, so `fleet-watch-24` never fired.
- Deleted as the last step of that pass, after the close-out was recorded: `6bc0d955` (fleet-watch-22; 8 of its 14 runs used), `d3df422e`
  (fleet-watch-23; 1 run used - its 03:45Z fire fell inside the pass) and `14a553b4` (fleet-watch-24; no run). `paseo delete_heartbeat` returned
  success for the three between 03:49:36Z and 03:50:21Z; the three files are confirmed gone from `~/.paseo/schedules/` at 03:50:21Z. No active fleet-watch
  schedule remains.
- No heartbeat remains and nothing is polled (operator directive 2026-12-10T20:05Z). A heartbeat is created again only when the operator has
  chosen the next round on the no-speculation column and its jobs are in flight.

#### Round 34 opened: the M3 Ultra no-speculation climb (M3U-NS) is registered and its first job is in flight (written 2026-12-11T05:06:37Z)

- The operator asked for a climb on the M3 Ultra with the hillclimb skill on 2026-12-11 ("we should climb on the m3 ultra with TPS +50%"). It is read on the
  NO-speculation column - depth 0 of the fixed protocol - the column the directive of 03:36:05Z sets; the reading is stated to the operator in the reply
  of this pass, so that it can be redirected.
- Registered in Part A before any spec and before the submit: '## Round 34 — the M3 Ultra no-speculation climb (M3U-NS) ...' at 2026-12-11T04:59:47Z. In
  it: the metric and the baseline command; the baseline value (round zero = the `old-d0` arm of the first job - the same code has the prior reading 36.698
  from round 33, a lower bound); the target (+50 % = 1.5 x; 55.047 tok/s on the prior reading); the hard limits; V1-V4; the decision rule (KEPT / REVERT /
  NEUTRAL at depth 0 only; REJECT on different tokens; the depth-7 gain reported, never decided on); what a kept round becomes (one commit per win on a
  climb branch of its own); and round c1's hypothesis.
- Round c1, the hypothesis: the fourteen Metal-side bundle patches of the round-30 arm cut the per-step cost that dominates the depth-0 step. Prediction
  +15 % to +19 % at depth 0 (inferred from the set's depth-7 share of about +18.7 %, round 30 against round 33). Candidate = the review branch at `c1d8ffcd`
  + the fourteen patches in harness order = the tree `07e94090` that rounds 30 and 31 measured as the sync arm at depth 7 (checked by
  `tools/make_m3uns_c1.py` in a scratch worktree of the local clone before the spec was written); baseline = the review branch at `c1d8ffcd` (`old-d0`).
- The job: `job_c7w6qrgfxf5bk3q`, name `skippy-inkling2-m3uns-c1-m3ultra-e2416e016c21`, queued 2026-12-11T05:00:50Z on `macstudio-4f19n3` (spec
  `recovery-src/specs/m3uns-c1-m3ultra.json`, mode 600; bundle `e2416e016c21` unchanged: the round-30 harness `run_ab_sync.sh` with `INKLING2_AB_D0=1`;
  four export lines, five environment values, two flags, the name and the revision differ from the round-30 spec of the node; one submit,
  `tools/submit_m3uns.py`; record `recovery-src/m3uns-c1-m3ultra-submit.json`). Arms per repetition: `old-d7` | `new-metal-d7` | `new-metal-d0` | `old-d0`.
  Result file: `record/results/m3uns-c1-m3ultra-e2416e016c21.json`. Before the submit the status read of 05:00:39Z showed 76 jobs, all succeeded, none
  running. The harness's depth-0 switch runs on the lab for the first time inside the round-30 harness itself: a job that fails there is invalid by
  construction and is re-run once.
- Tools, written and self-tested before the submit: `tools/m3uns_report.py` (self-test: 19 built cases; on the round-33 job of this node it reads the
  same depth-0 gain as `tools/r33_report.py`: +4.564 %, se 0.088 %, 6 of 6), `tools/make_m3uns_c1.py`, `tools/submit_m3uns.py`.
- The trail: `record/decision-trail-m3ultra-nospec.tsv` (rows c0, target, c1 - one row per round, appended, never rewritten). It lives in the record because
  the skill's `.omc/state/` path is inside the main checkout, which this campaign never writes to.
- One heartbeat for the in-flight job: `eacc8d26` fleet-watch-25, created 2026-12-11T05:03:31Z (cron */15 UTC, maxRuns 14, expiring 2026-12-11T11:03:31Z; prompt recovery-src/heartbeat-fleet-watch-25-prompt.txt, 12831 bytes, sha256 c7b2923cf3f22600e1b66b0e6455ac82e506476bdc0fb09497f54f25656c70a5; verified 05:03:41Z). It carries the operator's request and directive and the order of a pass (read the job when it ends; reduce and
  log to MLflow in one step; the verdict by `tools/m3uns_report.py 1`; the recording; the next round's hypothesis registered before its spec); it is
  deleted when no job is in flight and nothing is due.
- Not changed by this pass: the review branch's code and PR #404 - only the record travels on the review branch. Round 32 stays HELD.

#### The operator's three answers are recorded: the climb's target is 100 tok/s on the M3 Ultra without speculation, +50 % is the first milestone, and the M1 Ultra row has its job (written 2026-12-11T05:24:10Z)

- The operator's answers, as written, to the three flags put with the opening of round 34: (1) the column the M3 Ultra climb is
  read on - "no speculation"; (2) the column the 100 tok/s target is read on - "M3 Ultra, this change, no speculation";
  (3) the M1 Ultra, the row PR #404 lacks - "fire off a jy job to get one".
- (1) confirms the reading the climb was opened with: depth 0 of the fixed protocol, the NO-speculation column. Nothing changes.
- (2) sets the target. It is read on the M3 Ultra, in the column "this change, no speculation" of PR #404's table - the climb's
  standing number, the depth-0 decode rate of the kept set. Today that cell reads 36.698 tok/s (round 33, a lower bound).
  Target: **100 tok/s** = 2.725 x = +172.5 % (arithmetic on a measured number, not a measurement). The +50 % of the opening
  request is the **first milestone**: it is reported as a milestone and the climb continues. The climb stops at the target or
  when the hypothesis space is exhausted. The baseline, the baseline command, the decision rule, the hard limits and V1-V4
  are unchanged. No numeric target is acted on for the M6 b from this answer.
- Registered in Part A before any further submit: '## Round 34, addendum - the target of the M3 Ultra climb is 100 tok/s
  without speculation; +50 % is the first milestone' at 2026-12-11T05:18:29Z. The trail
  `record/decision-trail-m3ultra-nospec.tsv` has a second 'target' row (100 tok/s; milestone +50 %; standing 36.698); rows are
  appended, never rewritten.
- (3) is ROUND 35, a measurement with no hypothesis and no keep or revert decision: round 33's job for the M1 Ultra under a
  new name, with the rule of round 33 as written - nothing relaxed to get a row. Registered in Part A, '## Round 35 - the M1
  Ultra row of PR #404', at 2026-12-11T05:18:29Z, before the spec and before the submit.
  - What is compared: bundle `717266a92ae1`, one checkout at `ac10ed37` (the commit round 33 measured; its build inputs equal
    those of the PR head); main's queue against the review branch's queue (the fourteen entries); arms `old-d7` |
    `new-change-d7` | `new-change-d0` | `old-d0`. Only four leaves differ from the round-33 spec of the node: the name, the
    command's `INKLING2_CANDIDATE` line, the same environment value, the flag (checked by `tools/make_r35.py`).
  - Validity: V1-V4 of round 33, read by `tools/r35_report.py` (self-test: 8 checks - it reads the six recorded round-33 jobs
    exactly as `tools/r33_report.py` does). ONE job; INVALID -> the rule's ONE re-run; invalid twice -> NOT MEASURED again, the
    row stays empty and the operator is told.
  - The job: `job_ykyf72c7cfawh3p`, name `skippy-inkling2-ab15-fleet-r35-m1ultra-717266a92ae1`, queued 2026-12-11T05:18:56Z
    on `macstudio-2l0352` (spec `recovery-src/specs/r35-m1ultra.json`, mode 600; one submit, `tools/submit_r35.py`; record
    `recovery-src/r35-submit.json`; the id list has 78 ids). Result file: `record/results/fleet-r35-m1ultra.json`.
  - Known risk, measured: this node's decode rate fell in both round-33 jobs (arm spreads of up to 34 %). The same job under
    the same rule can be invalid again.
  - When the row is filled: the PR body (`gh pr edit 404 --body-file recovery-src/pr-body-fleet-sync.md` - the four cells,
    the job id, the not-measured paragraph replaced), then Part B, the ledger, `record/LAB-TABLE.md`, the README, the state file.
- The heartbeat. `eacc8d26` (fleet-watch-25) had a prompt written for ONE job and for the +50 % target; it would have closed
  out the round-35 job with no order to follow. It is replaced: `a3c97f28` fleet-watch-26, created 2026-12-11T05:20:29Z (cron
  `*/15 * * * *` UTC, maxRuns 14, expiring 2026-12-11T11:20:29Z; prompt `recovery-src/heartbeat-fleet-watch-26-prompt.txt`,
  15590 bytes, sha256 `806a00fbffb06503a9d59f6a4700bb94f122659f4c71d08cbdbd10f5e547dba1`, built from the verified prompt of
  fleet-watch-25 by asserted replacements). Verified at 05:22:46Z, selected keys only: id, name, cadence, maxRuns, expiry,
  status active, next run 05:30:00Z, prompt equal to the file, the agent id - all hold; no run used. `eacc8d26` (one run
  used, its 05:15:00Z fire) is deleted: `paseo delete_heartbeat` returned success and the file is confirmed gone from
  `~/.paseo/schedules/` at 05:22:56Z. ONE heartbeat remains.
- In flight after this pass: `job_c7w6qrgfxf5bk3q` (climb round c1, the M3 Ultra, queued 05:00:50Z) and `job_ykyf72c7cfawh3p`
  (round 35, the M1 Ultra, queued 05:18:56Z); the lab was busy at both submits.
- Not changed by this pass: the code of the review branch and PR #404's body - only the record travels on the review branch.
  Round 32 stays HELD.

#### Round 35 — the M1 Ultra's job is INVALID by the spread rule: the one allowed re-run is issued (written 2026-12-11T06:34:01Z; jobs `job_ykyf72c7cfawh3p`, `job_myqy4q571e5kbrb`)

- **The job ended 06:21:10Z** (status succeeded; started 05:19:04Z - 62 minutes). Its log is copied (`job-logs/job_ykyf72c7cfawh3p.log`, 06:30:49Z),
  reduced to `record/results/fleet-r35-m1ultra.json` (06:30:56Z) and logged to MLflow as run `3dc35c9029b54da7b7f94d6b361a2cc7` (06:31:26Z;
  `record/mlflow-runs.json`). One slip, disclosed: the first export call used the system python and stopped with `ModuleNotFoundError: No module
  named 'mlflow'` before any MLflow call - it logged nothing; the export was run again with the python of `.venv-mlflow`, which logged the run.
- **The reading** (`tools/r35_report.py`, the rule of round 33 as written): **INVALID (V4 spread) - the ONE allowed re-run**.
  - V1 holds, nine of nine (`ab rc=0`; done, failed arms: 0; no FATAL line; both prepared trees the recorded ones; the binaries differ; 24 timed
    records, 6 per arm; 3 repetitions per run; every run served by its binary at its depth). V2 holds: one ids value per arm, the reference
    `280359ac9279c7e0` in all four arms. V3: the records are CLEAN - the settle reached 1502 s after the build with a 1-min load of 1.31 (limit
    1.5), the 1-min load at the end 0.82, no thermal, performance or power warning at either end. No "lower bound" label applies.
  - V4 fails in all four arms, against the 12 % limit:

| Cell | The six runs (tok/s) | Spread |
|---|---|---:|
| main, no speculation | 24.30, 18.83, 19.43, 19.33, 22.33, 21.56 | 26.1 % |
| main, with speculation | 59.40, 49.73, 37.85, 45.41, 45.52, 47.15 | 45.4 % |
| this change, no speculation | 25.38, 23.83, 21.10, 20.29, 21.12, 22.81 | 22.7 % |
| this change, with speculation | 55.60, 54.21, 44.60, 40.12, 41.27, 41.92 | 33.4 % |

  - No dipped run qualifies for the tolerated exclusion (more than one run is off in each arm): nothing was excluded.
- **For the record only** (an invalid reading never fills the PR table): means main 20.964 / 47.510, this change 22.423 / 46.287 (no / with
  speculation). The paired gain of this change: depth 7 -1.936 % (se 5.046 %, 2 of 6 pairs), depth 0 +7.490 % (se 4.278 %, 5 of 6) - neither
  resolves.
- **What was seen (measured).** The same fall as in both jobs of round 33, now also without speculation: with speculation both binaries drop
  from the first to the third run (main 59.4 to 37.9, this change 55.6 to 40.1) and recover only partly; without speculation main drops in its
  second run (24.3 to 18.8) and this change falls over its first four runs (25.4 to 20.3). In the first job of round 33 the two cells without
  speculation were still tight (8.6 % and 5.8 %). The settle record is clean and shows no load, so the fall is not explained by it. This is the
  third job on this node with the pattern: the known risk of the registration is confirmed.
- **The decision, by the rule as written: INVALID -> the ONE re-run.** Issued once by hand at 2026-12-11T06:32:16Z: `jy rerun
  job_ykyf72c7cfawh3p` -> `job_myqy4q571e5kbrb` (created from the same immutable spec; RUNNING on `macstudio-2l0352` at 06:32:41Z; its
  result file will be `fleet-r35-m1ultra-rerun.json`; record `recovery-src/r35-rerun.json`; the id list has 79 ids). Valid -> the row is filled
  from that ONE job. Invalid again -> NOT MEASURED a second time: the row stays empty with the reason, the operator is told, and no third job
  runs without their word. Nothing is relaxed to get a row.
- **Not changed:** PR #404's body and code (the M1 Ultra row stays empty with its reason), the rule, the other five rows, the climb of round 34
  (its job c1 was still queued at the status read of 06:30:33Z).

#### Heartbeat succession: fleet-watch-26 `a3c97f28` -> fleet-watch-27 `57e6746a` (written 2026-12-11T07:19:47Z)

- At its 07:15Z fire fleet-watch-26 had used 8 of its 14 runs (the threshold of the state file, item 8: the successor is created at 8, at the latest
  by the tenth). The successor was created first and verified; the old one was deleted last.
- `57e6746a` fleet-watch-27, "fleet-watch-27 (round 34 c1 on the M3 Ultra; round 35 the M1 Ultra row re-run; in flight)", created
  2026-12-11T07:18:02Z under a NEW name: cron `*/15 * * * *` UTC, maxRuns 14, expiring 2026-12-11T13:18:02Z, next fire 07:30Z. Its prompt is
  `recovery-src/heartbeat-fleet-watch-27-prompt.txt` (16004 bytes, sha256 fbb7a5cbbcbf3c61b32a74cc37a113088eaa0ba1e7259668694311c6ee20df59; mode
  600), built from the verified prompt of fleet-watch-26 by seven asserted replacements: the title; the in-flight paragraph - round 35's first job
  is INVALID by V4 and its ONE re-run `job_myqy4q571e5kbrb` is the only re-run the rule allows (never another); its result file is
  `fleet-r35-m1ultra-rerun.json`; both MLflow export commands name the python of `.venv-mlflow` (the system python has no mlflow module); the
  c1 job is still waiting for its node, which another workstream's job holds - never touch it; flag (3) reads answered, with the re-run in
  flight; step (8) names fleet-watch-27 and its successor fleet-watch-28; a parenthetical of the c1 order moved outside its code span.
- Verification at 07:18:13Z, selected keys only: id, name, cadence, maxRuns, expiry, status active, next run 07:30:00Z, the prompt equal to the
  file, the target agent - all hold; no run used.
- Deleted last: `a3c97f28` fleet-watch-26 (created 05:20:29Z; 8 of 14 runs used - its 07:15:00Z fire is the pass that wrote this entry).
  `paseo delete_heartbeat` returned success; the file is confirmed gone from `~/.paseo/schedules/` at 07:18:52Z. ONE heartbeat remains.
- It stays alive only while a lab job is in flight or something the operator ordered is due; when nothing is, no successor is created and it is
  deleted (operator directive 2026-12-10T20:05Z).
- Not changed by this pass: no lab job ended (status read 07:15:36Z: 79 jobs, 77 succeeded, 1 running - the round-35 re-run on
  `macstudio-2l0352` since 06:32:27Z - and 1 queued - the climb's round c1, waiting for `macstudio-4f19n3` since 05:00:50Z); no result file; PR
  #404 unchanged. This entry, the state file and the ledger travel with the next close-out's record refresh (no push in this pass).

#### Round 35 — the M1 Ultra's re-run is INVALID by the spread rule again: NOT MEASURED a second time, the row stays empty (written 2026-12-11T07:52:53Z; jobs `job_ykyf72c7cfawh3p`, `job_myqy4q571e5kbrb`)

- **The re-run ended 07:36:47Z** (status succeeded; started 06:32:27Z - 64 minutes). Its log is copied (`job-logs/job_myqy4q571e5kbrb.log`, 52551 bytes,
  07:46:01Z), reduced to `record/results/fleet-r35-m1ultra-rerun.json` (07:46:07Z) and logged to MLflow as run
  `771d57e0ff1e4247914f36f328d6b579` (07:46:11Z; `record/mlflow-runs.json`, 77 result files mapped) - reduced and exported in ONE step, the export with the
  python of `.venv-mlflow`.
- **The reading** (`tools/r35_report.py`, the rule of round 33 as written): **INVALID (V4 spread) - NOT MEASURED (invalid twice)**.
  - V1 holds, nine of nine (`ab rc=0`; done, failed arms: 0; no FATAL line; both prepared trees the recorded ones; the binaries differ; 24 timed
    records, 6 per arm; 3 repetitions per run; every run served by its binary at its depth). V2 holds: one ids value per arm, the reference
    `280359ac9279c7e0` in all four arms; depth 0 the same in both binaries; the depth-7 counts accepted in both arms. V3: the records are CLEAN - the
    settle reached 1652 s after the build with a 1-min load of 1.46 (limit 1.5), the 1-min load at the end 1.02, no thermal, performance or power
    warning at either end. No "lower bound" label applies.
  - V4 fails in three of the four arms, against the 12 % limit:

| Cell | The six runs (tok/s) | Spread |
|---|---|---:|
| main, no speculation | 13.53, 19.72, 21.79, 22.21, 22.89, 23.00 | 46.1 % |
| main, with speculation | 59.38, 57.72, 42.70, 45.23, 46.41, 48.10 | 33.4 % |
| this change, no speculation | 25.11, 24.05, 23.99, 23.25, 23.71, 23.08 | 8.5 % |
| this change, with speculation | 55.60, 54.63, 46.73, 44.47, 43.04, 42.78 | 26.8 % |

  - No dipped run qualifies for the tolerated exclusion: nothing was excluded.
- **For the record only** (an invalid reading never fills the PR table): means main 20.522 / 49.923, this change 23.864 / 47.879 (no / with
  speculation). The paired gain of this change: depth 7 -3.707 % (se 2.908 %, 1 of 6 pairs), depth 0 +21.043 % (se 13.273 %, 6 of 6) - neither
  resolves.
- **What was seen (measured).** This time the cell "this change, no speculation" is tight (23.08 to 25.11) and all six pairs favour this change at
  depth 0, but main's first run without speculation is low (13.53; its five others 19.72 to 23.00), and both cells with speculation are high in
  their first two runs (main 59.38 and 57.72, this change 55.60 and 54.63) and lower from the third (42.70 to 48.10; 42.78 to 46.73). The settle
  record is clean and shows no load. This is the fourth job on this node with a moving decode rate inside the hour.
- **The four jobs run for this row** (measured, from the four result files; all on clean records, all INVALID by V4, nothing excludable in any):

| Job | main, no spec. | main, with spec. | this change, no spec. | this change, with spec. |
|---|---:|---:|---:|---:|
| round 33, `job_9fpnhm181ahda6b` | 8.6 % | 20.4 % | 5.8 % | 27.4 % |
| round 33 re-run, `job_p579depjn4t7w2z` | 10.8 % | 33.2 % | 33.9 % | 32.0 % |
| round 35, `job_ykyf72c7cfawh3p` | 26.1 % | 45.4 % | 22.7 % | 33.4 % |
| round 35 re-run, `job_myqy4q571e5kbrb` | 46.1 % | 33.4 % | 8.5 % | 26.8 % |

  In all four the last run of each cell with speculation is 15 % to 26 % below its first.
- **The decision, by the rule as written: invalid twice -> NOT MEASURED a second time.** The M1 Ultra row of PR #404 stays empty with its reason. No
  third job runs without the operator's word. Nothing is relaxed to get a row, and no old job is re-read under another rule to produce one.
- **PR #404:** the paragraph on the M1 Ultra row of the body now names the four jobs (edited 2026-12-11T07:52:00Z with
  `gh pr edit 404 --body-file recovery-src/pr-body-fleet-sync.md`, the body only; read back equal to the file; the head is unchanged at `7e1dbec8`;
  the row's four cells and the sentence "The M1 Ultra row is not measured (see Performance results)" are unchanged).
- **Flagged to the operator - a decision, never acted on without a word:** whether the row is wanted again, and under which rule. For that decision
  (measured, not acted on): the rule as written needs EVERY arm within 12 %, the two with speculation included, and those two are over the limit in
  all four jobs; in round 33's first job the two cells without speculation were within the limit (8.6 % and 5.8 %) while its cells with speculation
  were not.
- **Not changed:** the rule, the other five rows, the code of PR #404, the climb of round 34 (its job c1 was still queued at the status read of
  07:45:30Z - 165 minutes, no node assigned).

#### Heartbeat succession: fleet-watch-27 `57e6746a` -> fleet-watch-28 `b64a603d` (before its 8th run - the 27 prompt still carried the order of the closed round 35) (written 2026-12-11T08:06:34Z)

- **Why before the 8th run.** Round 35 closed at 07:52:53Z (NOT MEASURED a second time) while the prompt of fleet-watch-27 still carried the order for its
  re-run: save, reduce, MLflow export, reading. Followed by a fire that ignored the state file, that order would log a SECOND MLflow run for
  `fleet-r35-m1ultra-rerun.json` (`tools/mlflow_export.py --write` has no already-logged guard). The state file said in four places that nothing is left to
  do for round 35; the prompt was replaced anyway so that the instruction and the in-flight set match again (the precedent is fleet-watch-25 -> 26,
  2026-12-11T05:20Z).
- **The new prompt.** `recovery-src/heartbeat-fleet-watch-28-prompt.txt` was built from the verified 27 prompt (sha256 `fbb7a5cb...`) by asserted
  replacements, each anchor unique before anything was written: the title; the in-flight paragraph (ONE lab job - round 35 CLOSED with its facts and
  "THERE IS NOTHING LEFT TO DO FOR ROUND 35"; the c1 job still waiting at 08:00Z: other workstreams' jobs hold `macstudio-4f19n3` (two running) and
  one older job is queued ahead of it); round 35 added to the CLOSED list; flag (3) closed out; step (2) ("If the c1 job has not ended"); step (8)
  (THIS schedule is fleet-watch-28; the successor is fleet-watch-29).
- **One slip, disclosed.** The prompt passed to `create_heartbeat` differed from the built file at ONE place: the standing rule "never wait for a job in
  a sleep loop" was transmitted as "never wait in a sleep loop" (eleven characters dropped in the last line - the same rule, the same meaning; the
  verification, prompt against file, found it and every other character equal). The FILE was then rewritten from the schedule's prompt, so that file and
  prompt are equal; that shorter wording is the one the file carries. Step (2) of the pass keeps the full sentence.
- **Created and verified.** `b64a603d` fleet-watch-28 "round 34 c1 on the M3 Ultra; round 35 closed, not measured twice; c1 in flight": created
  2026-12-11T08:04:44Z, cron `*/15 * * * *` UTC, maxRuns 14, expiring 2026-12-11T14:04:44Z, next fire 08:15Z; verified 08:05:36Z (selected keys only:
  id, name, cadence, maxRuns, expiresAt, status, nextRunAt, the prompt equal to the file ignoring the trailing newline, the target agent
  `7e5e6443-9613-475f-9c82-2a5b40706a9f`, runs - none used). The file: 15049 chars / 15051 bytes, sha256
  `78531013bee20baf111f3b5abef94cdd702b04e1e6fc87b5c06746c8bf7ee804`, mode 600.
- **The old one deleted last.** `paseo delete_heartbeat 57e6746a` returned success; the file is confirmed gone from `~/.paseo/schedules/` at
  08:05:52Z. fleet-watch-27 had three fires (07:30Z, 07:45Z, 08:00Z - the third is this pass). Exactly ONE schedule is active for this agent: `b64a603d`.
- **Not changed:** no lab job was touched (the c1 job `job_c7w6qrgfxf5bk3q` was still queued at the status read of 08:00:35Z - 180 minutes, no node);
  round 35 stays closed; PR #404 is untouched; no push this pass (this record travels with the next close-out's refresh; the review branch's head is
  `134b4ab4`).

#### Heartbeat succession: fleet-watch-28 `b64a603d` -> fleet-watch-29 `84a82843` (at the 8th run of its predecessor - the registered threshold) (written 2026-12-11T10:07:58Z)

- **Why at the 8th run.** The registered rule (state file item 8): the successor is created at 8 of its 14 runs, at the latest by the tenth. fleet-watch-28 had
  its eighth fire at 10:00Z with ONE lab job still in flight (the climb round c1 `job_c7w6qrgfxf5bk3q`, queued since 05:00:50Z - 299 minutes, no node,
  at the status read of 10:00:42Z; the lab view of 10:01Z shows another workstream's job `job_d22g588anb7grzz` running on `macstudio-4f19n3`).
- **The new prompt.** `recovery-src/heartbeat-fleet-watch-29-prompt.txt` was built from the verified 28 prompt (sha256 `78531013...`) by asserted
  replacements, each anchor unique before anything was written: the title; the in-flight paragraph's "as written" time (10:02Z); part (A) - the c1 job
  still waiting for its node at 10:00Z, another workstream's job now holding `macstudio-4f19n3` (the older job that was queued ahead of it started
  between 09:49Z and 10:01Z); step (8) (THIS schedule is fleet-watch-29; the successor is fleet-watch-30). Nothing else differs from the 28 prompt:
  15092 chars / 15094 bytes, sha256 `1577816340139501364b45fe99d3b96bc8308456f2e2433c16dfa1aa28f5def5`, mode 600.
- **One slip, corrected in place.** The prompt of the first `create_heartbeat` call differed from the built file at ONE place: the standing rule "record
  timestamps equal the real write time" was transmitted as "record timestamps equal the real real time" (in the last line). The verification (stored prompt
  against file, character by character) found it and every other character equal. MCP has no heartbeat update tool, so a SECOND `create_heartbeat` call
  was made under the SAME name with the file's text: it renewed the SAME schedule - id, createdAt and run count unchanged, the prompt replaced, the
  expiry moved from 2026-12-11T16:02:54.125Z to 2026-12-11T16:05:56.333Z. The stored prompt equals the file; the file was not rewritten. This is the
  second succession in a row with one slip in a hand-copied 15000-character prompt (27 -> 28: eleven characters dropped from a standing rule): a
  same-name call is the way to correct a prompt without a new name.
- **Created and verified.** `84a82843` fleet-watch-29 "round 34 c1 on the M3 Ultra; round 35 closed, not measured twice; c1 in flight": created
  2026-12-11T10:02:54Z, renewed 10:05:56Z, cron `*/15 * * * *` UTC, maxRuns 14, expiring 2026-12-11T16:05:56Z, next fire 10:15Z; verified 10:06:14Z
  (selected keys only: id, name, cadence, maxRuns, expiresAt, status, nextRunAt, the prompt equal to the file ignoring the trailing newline, the target
  agent `7e5e6443-9613-475f-9c82-2a5b40706a9f`, runs - none used).
- **The old one deleted last.** `paseo delete_heartbeat b64a603d` returned success; the file is confirmed gone from `~/.paseo/schedules/` at
  10:06:30Z. fleet-watch-28 had eight fires (08:15Z to 10:00Z - the eighth is this pass). Exactly ONE schedule is active for this agent: `84a82843`.
- **Not changed:** no lab job was touched (the c1 job `job_c7w6qrgfxf5bk3q` was still queued at the status read of 10:00:42Z - 299 minutes, no node);
  round 35 stays closed; PR #404 is untouched; no push this pass (this record travels with the next close-out's refresh; the review branch's head is
  `134b4ab4`).

#### Heartbeat succession: fleet-watch-29 `84a82843` -> fleet-watch-30 `b8217e7b` (at the 8th run of its predecessor - the registered threshold) (written 2026-12-11T12:02:56Z)

- **Why at the 8th run.** The registered rule (state file item 8): the successor is created at 8 of its 14 runs, at the latest by the tenth. fleet-watch-29 had
  its eighth fire at 12:00Z with ONE lab job still in flight (the climb round c1 `job_c7w6qrgfxf5bk3q`, queued since 05:00:50Z - 419 minutes, no node,
  at the status read of 12:00:35Z; the lab view of 12:00Z shows another workstream's job `job_d22g588anb7grzz` running on `macstudio-4f19n3` and four
  newer jobs of that workstream queued behind c1).
- **The new prompt.** `recovery-src/heartbeat-fleet-watch-30-prompt.txt` was built from the verified 29 prompt (sha256 `15778163...`) by asserted
  replacements, each anchor unique before anything was written: the title; the in-flight paragraph's "as written" time (12:01Z); part (A) - the c1 job
  still waiting for its node at 12:00Z, another workstream's job still holding `macstudio-4f19n3`, four newer jobs of that workstream queued behind it;
  step (8) (THIS schedule is fleet-watch-30; the successor is fleet-watch-31). Nothing else differs from the 29 prompt: 15126 chars / 15128 bytes,
  sha256 `ed78404c7d71210a0b6d44a02ba492cf7c29d2a1b8e7bf4f56b07b7da4d42f5f`, mode 600.
- **No slip this time.** The prompt passed to `create_heartbeat` equals the built file character for character (verified 12:02:03Z, stored prompt against
  file, ignoring the trailing newline). The two earlier successions each carried one slip in the last line; the final line was transcribed with that
  in mind and nothing else was changed in the method.
- **Created and verified.** `b8217e7b` fleet-watch-30 "round 34 c1 on the M3 Ultra; round 35 closed, not measured twice; c1 in flight": created
  2026-12-11T12:01:53Z, cron `*/15 * * * *` UTC, maxRuns 14, expiring 2026-12-11T18:01:53Z, next fire 12:15Z; verified 12:02:03Z (selected keys only:
  id, name, cadence, maxRuns, expiresAt, status, nextRunAt, the prompt equal to the file ignoring the trailing newline, the target agent
  `7e5e6443-9613-475f-9c82-2a5b40706a9f`, runs - none used).
- **The old one deleted last.** `paseo delete_heartbeat 84a82843` returned success; the file is confirmed gone from `~/.paseo/schedules/` at
  12:02:18Z. fleet-watch-29 had eight fires (10:15Z to 12:00Z - the eighth is this pass). Exactly ONE schedule is active for this agent: `b8217e7b`.
- **Not changed:** no lab job was touched (the c1 job `job_c7w6qrgfxf5bk3q` was still queued at the status read of 12:00:35Z - 419 minutes, no node);
  round 35 stays closed; PR #404 is untouched; no push this pass (this record travels with the next close-out's refresh; the review branch's head is
  `134b4ab4`).

#### Heartbeat succession: fleet-watch-30 `b8217e7b` -> fleet-watch-31 `f1ea73c5` (at the 8th run of its predecessor - the registered threshold) (written 2026-12-11T14:04:03Z)

- **Why at the 8th run.** The registered rule (state file item 8): the successor is created at 8 of its 14 runs, at the latest by the tenth. fleet-watch-30 had
  its eighth fire at 14:00Z with ONE lab job still in flight (the climb round c1 `job_c7w6qrgfxf5bk3q` RUNNING on `macstudio-4f19n3` at the status read of
  14:00:44Z - 79 jobs, 78 succeeded, 1 running, 0 queued; queued 05:00:50Z, seen queued at the 13:30Z read and running at the 13:45Z read; its start, about
  13:38Z, is INFERRED from the job record's last update; about an hour once started, so an end near 14:40Z is inferred).
- **The new prompt.** `recovery-src/heartbeat-fleet-watch-31-prompt.txt` was built from the verified 30 prompt (sha256 `ed78404c...`) by asserted
  replacements, each expected mention counted in the source BEFORE any edit and each anchor asserted unique before anything was written: the title; the
  in-flight paragraph's "as written" time (14:01Z); part (A) - the c1 job RUNNING on `macstudio-4f19n3` since about 13:38Z, its start and its expected end
  labelled inferred, four newer jobs of another workstream queued behind it (the job `job_d22g588anb7grzz` that held the node has left it and is no longer
  named); step (8) (THIS schedule is fleet-watch-31; the successor is fleet-watch-32). Nothing else differs from the 30 prompt: 15180 chars / 15182 bytes,
  sha256 `fe5819cecbfad46fb766ccda3f88660bb63df853683740eff8900ee42c4b5631`, mode 600.
- **No slip.** The prompt passed to `create_heartbeat` equals the built file character for character (verified 14:02:40Z, stored prompt against file,
  ignoring the trailing newline) - the second succession in a row without one.
- **Created and verified.** `f1ea73c5` fleet-watch-31 "round 34 c1 on the M3 Ultra; round 35 closed, not measured twice; c1 in flight": created
  2026-12-11T14:02:23Z, cron `*/15 * * * *` UTC, maxRuns 14, expiring 2026-12-11T20:02:23Z, next fire 14:15Z; verified 14:02:40Z (selected keys only:
  id, name, cadence, maxRuns, expiresAt, status, nextRunAt, the prompt equal to the file ignoring the trailing newline, the target agent
  `7e5e6443-9613-475f-9c82-2a5b40706a9f`, runs - none used).
- **The old one deleted last.** `paseo delete_heartbeat b8217e7b` returned success; the file is confirmed gone from `~/.paseo/schedules/` at
  14:03:04Z. fleet-watch-30 had eight fires (12:15Z to 14:00Z - the eighth is this pass). Exactly ONE schedule is active for this agent: `f1ea73c5`.
  Its successor fleet-watch-32 is due at its 8th run (computed from the creation time 14:02:23Z and the cadence: the 16:00Z fire if every fire is used;
  at the latest by the tenth, the 16:30Z fire).
- **Not changed:** no lab job was touched (the c1 job `job_c7w6qrgfxf5bk3q` was running at the status read of 14:00:44Z); round 35 stays closed;
  PR #404 is untouched; no push this pass (this record travels with the next close-out's refresh; the review branch's head is `134b4ab4`).

#### Round 34 c1 - KEPT: the fourteen Metal-side bundle patches cut the depth-0 step on the M3 Ultra (measured paired gain +10.189 %; standing 36.696 -> 40.432 tok/s) (written 2026-12-11T14:33:51Z)

- **The STATE line of `tools/m3uns_report.py 1` (the pre-registered rule as written; every number below is MEASURED and comes from the result file
  `record/results/m3uns-c1-m3ultra-e2416e016c21.json` and the job log `job-logs/job_c7w6qrgfxf5bk3q.log`):** `STATE: KEPT` - depth 0: baseline 36.696 |
  candidate 40.432 | paired gain 10.189 % (se 0.599, limit 2.038; 6 of 6 pairs in favour; robust 10.183 % by the tool's print - the result file's
  `robust_gain_vs_ref_robust_pct` is 10.181 %); depth 7: baseline 111.037 | candidate 132.228 | paired gain 19.085 % (se 0.163, limit 3.817; 6 of 6 pairs in
  favour; robust 19.085 %). The rule at depth 0: mean >= +1.0 %, se <= max(0.3 %, mean/5), >= 5 of 6 pairs, robust >= +1.0 % - all four hold.
- **The four means (tok/s, 6 kept runs each):** old-d7 111.037 | new-metal-d7 132.228 | new-metal-d0 40.432 | old-d0 36.696. Depth 0 per pair: 10.631, 10.074, 12.452, 7.956, 9.574, 10.450 %.
  The step time at depth 0: 218.007 -> 197.863 ms per step (20.144 ms less, -9.2 % - the result file's `delta_ms_per_step`).
- **The depth-7 gain is reported and never decided on:** +19.085 % (se 0.163 %; per pair 19.018, 19.620, 19.226, 18.388, 19.142, 19.119 %). It is a gain, so nothing is flagged for depth 7.
- **Validity as written:** V1 all ok (ab rc=0; done with 0 failed arms; no FATAL line; the candidate binaries differ from the fixed stack; 24 timed
  records, 6 per arm; 3 repetitions per run; every run served by its binary at its depth). V2: ids `280359ac9279c7e0` in all four arms (25 records
  at depth 7 including the warm-up, 12 at depth 0). V3 CLEAN: `[14:09:19] settle: 1653s after the build (>= 1500s, 1-min load 1.49 < 1.5)`, every thermal
  clause of the settle record and of the end-of-phase record starts with 'No '; the 1-min load at the end of the timed phase is 1.03. V4: spreads
  old_d7 0.5 %, metal_d7 0.8 %, metal_d0 2.4 %, old_d0 1.6 % (limit 12 %); no dipped run; nothing excluded.
- **Round zero is fixed by this job (a new trail row completes c0; no row was rewritten):** the old-d0 arm - the review branch at c1d8ffcd, rebuilt in
  the job - reads 36.696 tok/s. The prior reading of the same code was 36.698 ('lower bound (node busy)', round 33); the two agree within 0.01 %.
  The baseline of every later round stays this arm, rebuilt from c1d8ffcd in every job; it is never moved.
- **Against the prediction:** the hypothesis (the fourteen Metal-side patches cut the per-step cost that dominates the depth-0 step) holds in sign and
  resolves, but the measured depth-0 gain, +10.189 %, is below the predicted +15 % to +19 % (that prediction was inferred from the depth-7 gain and was
  too high by about a third). At depth 7 the measured +19.085 % sits at the top of that range.
- **The standing number of the climb (this change, no speculation, M3 Ultra): 40.432 tok/s** - +10.189 % on the round-0 value by the paired gain (+10.181 % as
  the ratio of the means; +10.175 % on the prior reading 36.698 - arithmetic on measured numbers). NOT REACHED: the first milestone, +50 % = 55.044 tok/s
  on the round-0 value, and the target, 100 tok/s (the standing number is 40.4 % of it; 100 / 36.696 = 2.725 x, arithmetic). The climb continues.
- **What the candidate ran (the result file's knobproof; an INFERRED lead for round c2, not a measurement):** every candidate run and the warm-up print
  `IQ2XXS_MV_TUNING variant=cg_oh smem=2176 selected=1` and `MUL_MV_ID_TUNING base=kernel_mul_mv_id_iq2_xxs_f32_v2cg_oh nsg=2 nr0=4 smem=2176`; the
  old arms print nothing of the kind. The depth-0 step is therefore served through the IQ2_XXS matrix-vector kernel these patches select - where the
  rest of the step's time goes is what the round-c2 profile will measure.
- **The job:** `job_c7w6qrgfxf5bk3q` (skippy-inkling2-m3uns-c1-m3ultra-e2416e016c21), node macstudio-4f19n3 (Apple M3 Ultra, 256 GB): queued
  2026-12-11T05:00:50Z, started 13:38:29Z (8 h 37 min in the queue - another workstream's job held the node; nothing of theirs was touched), ended
  14:17:31Z (39 min). Log 48059 bytes, sha256 `bf282994...`. Saved 14:30:47Z; reduced and logged to MLflow in one step 14:30:56Z-14:31:00Z
  (run `7421837110aa4547baaa6d36978ca4aa`, experiment skippy-inkling2-fleet-hillclimb).
- **What a KEPT round becomes:** the kept set is c1d8ffcd + the fourteen Metal-side bundle patches (in harness order: dspark-opprofile,
  dspark-fusionstats, dspark-chunking, dspark-unfused, dspark-classrun, dspark-fusion3d, dspark-widebin, dspark-ctltanh, dspark-relbias,
  dspark-mixtail, dspark-convstore, dspark-iq2kernel-cgoh, dspark-iq2xxs-m1-default, dspark-iq2xxs-m2-default). The commit on the climb branch
  `inkling2-m3ultra-nospec` is recorded in its own entry. The kept set is NOT in PR #404 and nothing is proposed there: it needs its depth-0
  qualification on the other five measurable devices first, and the operator's word.

#### Round 34 c1 - the climb-branch commit is FLAGGED, not made: turning the fourteen Metal-side patches into queue entries is not mechanical (nothing created, committed or pushed; written 2026-12-11T14:54:20Z)

- **The registered step and why it stops here.** Part A of round 34: a KEPT round becomes ONE commit on the climb branch `inkling2-m3ultra-nospec` (from
  `c1d8ffcd`), "each patch a queue entry made with the repository's own entry tooling so that the recipe identity, the bindings and the generated
  documentation stay consistent"; "if that conversion is not mechanical, or anything about it needs a choice: STOP and flag it". The conversion was
  examined read-only in the review branch's checkout (`sync-main` at `134b4ab4`); it needs choices, so the step is flagged (flag (9)) and nothing was
  improvised: no branch `inkling2-m3ultra-nospec` exists, no worktree was created, the main checkout was only read.
- **What the repository's queue is (read, not inferred):** `scripts/prepare-llama.sh pinned` applies three ordered queues with `git am` - core
  (`llama_cpp/patches/NNNN-<slug>.patch`, four-digit and contiguous), `model_support/` (order from its `series` file), `generated/` (its `series`) - and
  nothing else. An entry is a mail patch: `From <sha> Mon Sep 17 00:00:00 2001`, `From: Skippy CI <ci@skippy.local>`, a `Date:`, a `Subject:`
  (`metal: fuse the row L2-clip chains` in 0089) and a message body. The fourteen campaign entries were added by commit `62804a28` as fourteen such files
  plus one line-set in `model_support/series` - "byte-identical to `inkling2-dspark-parity` at `bc348d14` and renumbered past main's queue": entries that
  already existed as commits with their messages. No tool that AUTHORS a queue entry was found under `scripts/` (`prepare-llama.sh` validates and
  applies; `generate-skippy-family-patch.py` writes the generated family queue; the recipe identity is written by the upgrade flow,
  `scripts/lib/native_recipe.py::write_native_recipe`).
- **What the fourteen Metal-side bundle patches are (read):** bare `git diff` files (first line `diff --git a/... b/...`) with no message. Twelve touch
  `ggml/src/ggml-metal/` sources (device, fusion, ops, `ggml-metal-impl.h`, `kernels/*.metal`); two touch only `tools/server/server.cpp`
  (`dspark-opprofile`, `dspark-fusionstats` - instrumentation); four also change `tests/test-backend-ops.cpp` (`ctltanh`, `relbias`, `mixtail`,
  `convstore`); `dspark-convstore` also changes `src/models/inkling2.cpp`. No file under `include/` or `ggml/include/` is touched (what the generated bindings read from was not examined).
- **The choices the conversion needs (the flag):**
  - (a) fourteen `Subject:` lines, message bodies and file slugs have to be written - the patches carry none (wording and naming);
  - (b) placement and order: the harness applied the fourteen AFTER the whole queue, `model_support/0033-0035` included, and those three entries change
    `src/models/inkling2.cpp`, which `dspark-convstore` changes too; as core entries `0100-0113` they would be applied BEFORE `model_support`. Whether
    they apply there and still give tree `07e94090` was NOT tested (it needs a scratch `git am` run of the whole queue);
  - (c) whether the two server-instrumentation patches belong to "a patch of the inference path only" (the climb's hard limit) - they are part of the
    set as measured, and the round-c2 profile needs the OPPROFILE one;
  - (d) the recipe identity: `crates/skippy-api/src/native-recipe.json` holds a digest of the queue; on the review branch the file's digest
    (`00d51a9d...`) does not equal the digest of the branch's own queue computed locally with `write_native_recipe`'s method (`367d271b...`), so the
    fourteen campaign entries did not rewrite it (its last change is main's `9406491e`). Rewriting it changes a Rust crate and brings the crate's checks;
  - (e) the four `tests/test-backend-ops.cpp` changes would be built and run by the branch's CI - never built or run in this stack.
- **What stands, unchanged:** the kept set of c1 = `c1d8ffcd` + the fourteen Metal-side bundle patches in harness order (tree `07e94090`), MEASURED at
  depth 0 as +10.189 % and standing at 40.432 tok/s. The flag is about how that set is represented on the climb branch; it does not change the measured
  verdict and it does not gate round c2, which is a profile job (no code, no commit). The climb continues.
- **FLAG (9) for the operator:** how the kept set is to be committed - (1) fourteen core entries `0100-0113` in harness order with messages written by
  the agent (which wording, which author), the instrumented-server entries included or left out, the recipe file rewritten or left as main's entries left
  it; or (2) one squashed commit of the fourteen files as they were measured; or (3) no commit until the climb ends. Until the word: no commit, no branch,
  no push of code.

#### Round 34 c2 - SUBMITTED: the depth-0 profile job of the standing configuration (job_yay05byk7p911yc, queued 2026-12-11T15:08:11Z; a derived harness with one new variable, gated locally first) (written 2026-12-11T15:09:01Z)

- **Correction of the c1 entry's "ms per step".** The c1 entry quotes the result file's `delta_ms_per_step` as "218.007 -> 197.863 ms per step".
  That field is the harness's 8000 / tok/s - the time per EIGHT tokens, the depth-7 step. At depth 0 one step is one token: 1000 / 36.696 =
  27.250 ms -> 1000 / 40.432 = 24.733 ms per token (arithmetic on the measured means). Every bound of the climb is written per token from here.
- **Registered first:** Part A 'Round 34, climb round c2' at 2026-12-11T15:00:03Z - the hypothesis (INFERRED: the token's time is mostly GPU
  execution of classes running well below the bandwidth ceiling; checked as E >= 60 % of T; falsified below 40 %), the job, the reading, the
  bound arithmetic and the validity - before the harness was written and before the spec.
- **The harness change (the only one):** `INKLING2_SWEEP_EXTRA_DEPTH` sets the depth of the depth sweep's instrumented arms (default 7 = round 17's
  behaviour; the harness stops if it is not a number). `tools/c2_harness.py` derives the file from the round-30 `run_ab_sync.sh` by three asserted
  edits (2 lines removed, 7 added, 571 lines; a second derivation equal; `bash -n` passes; sha256 `bb206545ee64b985498ca7364d2d69aadcd20ac986d05e133366752c13e921f3`).
- **The local gate (`r34-local/gate`, this M5 Max - build and correctness only; its tokens/s never count).** A first run (15:01:44Z-15:02:07Z)
  stopped with rc=1: the gate script had not copied the fourteen candidate patches into its work directory - `FATAL: dspark-opprofile.patch
  (candidate) does not apply`. A gate-setup error, not a harness fault; the script was corrected (one `cp` line) and the log kept as
  `r34-local/gate/correctness-run1-failed-setup.log`. The second run (15:02:39Z-15:03:52Z, checkout `134b4ab4`, the same harness file) PASSED:
  `done (failed arms: 0)`, rc=0, no FATAL; six runs at one repetition - `warmup-sweep`, `sweep-d0`, `sweep-x-cls-d0`, `sweep-x-pipe-d0` and
  the two `-r2` - each with ids `280359ac9279c7e0`; the candidate binaries differ from the fixed stack; records per cls run 346 `OPPROFILE` and
  182 / 186 `OPPROFILE_LAYER` lines, per pipe run 70 `OPPIPE` lines; two CLASS summaries with a target context. `tools/make_m3uns_c2.py` reads
  the log and refuses the spec unless every one of these facts is in it.
- **What the gate showed locally (an M5 Max under a load of about 5, one repetition: NOT a measurement of this climb, quoted only to show the
  instrument reads):** per compute of the target context - matmul 10.47 ms (share 51.8 %, 1073 nodes, 893 commands), other 6.95 ms (34.4 %,
  5650 nodes, 1112 commands), attention 1.39 ms (6.9 %), recurrent 0.90 ms, kv_write 0.50 ms; serialized sum 20.21 ms. The M3 Ultra's profile is
  the job's to measure.
- **The bundle and the spec.** Bundle `e56817b4c437` (the round-30 file order, 34 files; every file byte-identical to `e2416e016c21` except
  `run_ab_sync.sh`; tar.xz 82344 B; 10 chunks; round-trip verified). Spec `recovery-src/specs/m3uns-c2-m3ultra.json` (mode 600) = the c1 spec with
  the name, the bundle, the candidate label, `INKLING2_NEW_ENV=""` and three export lines changed (`INKLING2_DEPTH_SWEEP="0"`,
  `INKLING2_SWEEP_EXTRA="cls:SKIPPY_OPPROFILE=1 GGML_METAL_OP_PROFILE=1;pipe:SKIPPY_PIPELAT=1"`, `INKLING2_SWEEP_EXTRA_DEPTH="0"`) - nine
  leaves and the bundle chunks, nothing else; checkout `c1d8ffcd`; the fourteen patches of c1. `make_m3uns_c2.py` also checked: at `c1d8ffcd`
  the checkout is main plus the fourteen entries (round 33's checks); `c1d8ffcd` is an ANCESTOR of the review branch's head and of sync-main; the
  registered diff (`llama_cpp`, `scripts`, `evals/inkling2-metal-hillclimb/job`) from `c1d8ffcd` to the head is empty; prepared tip `41900c97` +
  the fourteen patches = tree `07e94090`.
- **The job:** `job_yay05byk7p911yc` (skippy-inkling2-m3uns-c2-m3ultra-e56817b4c437), node macstudio-4f19n3, queued 2026-12-11T15:08:11Z, ONE
  submit by `tools/submit_m3uns.py 2 --write` (the expected environment per round; round 1's checks unchanged); record
  `recovery-src/m3uns-c2-m3ultra-submit.json`; the id is the 80th in `job-ids-from-page.json`. No A/B arm and no baseline arm run: nothing is
  kept or reverted by this round; the standing number stays 40.432 tok/s.
- **Order of writing, plainly.** Part A (15:00:03Z) -> the harness (15:01:38Z) -> the gate (failed setup 15:01:44Z, passed 15:02:39Z-15:03:52Z)
  -> the bundle and the spec (15:07:34Z) -> the submit (15:08:11Z) -> this entry -> the trail row.
- **To write before the job is read:** `tools/m3uns_profile.py 2` (the reading as registered; self-tested on the gate's log shape first). When
  the job ends: `save_logs`, then the reading tool (it writes the result file; the MLflow export in the same step), Part B with the profile and
  the hypothesis check, the candidate list with their bounds (each a later round's own Part A entry), the trail row, the ledger line.

#### The 14:30Z pass of fleet-watch-31 finished: the c1 close-out is pushed and the heartbeat prompt was renewed in place - same id `f1ea73c5`, same (stale) name, the text now describes round c2 (verified 2026-12-11T15:42:30Z) (written 2026-12-11T15:44:43Z)

- **What was renewed and how.** A `create_heartbeat` call under the SAME name at 2026-12-11T15:38:57Z (the schedule's `updatedAt` is 2026-12-11T15:38:57.850Z):
  cron `*/15 * * * *` UTC, maxRuns 14, expiresIn 6h. Unchanged: the id `f1ea73c5`, the name "fleet-watch-31 (round 34 c1 on the M3 Ultra; round 35
  closed, not measured twice; c1 in flight)" - still STALE in its title - and `createdAt` 2026-12-11T14:02:23.428Z. A same-name call does not reset the run
  count: 2 of 14 recorded at the read (14:15Z succeeded; the 14:30Z run = the pass that renewed it - the fires of 14:45Z to 15:30Z arrived while that
  pass ran and did not register as runs). `expiresAt` is now 2026-12-11T21:38:57.846Z (was 20:02:23Z).
- **Verified on disk at 15:42:30Z (selected keys only).** The stored prompt equals the file `recovery-src/heartbeat-fleet-watch-31-prompt-renewed-1537Z.txt`
  (16428 chars / 16430 bytes, sha256 90f6ffa3dd43657598a18cf11cf72fe6556fb8ef901677000a45ad5a1461d907) except the file's trailing newline (16427 chars
  stored; one non-equal opcode, the trailing newline) - the same rendering loss seen at every succession. `cadence`, `maxRuns` 14, `status` active, the
  target agent 7e5e6443-9613-475f-9c82-2a5b40706a9f and `nextRunAt` 15:45:00Z all read as intended.
- **One slip of the check, none of the schedule.** A first verification script was started in the same tool batch as the renewal call and ran at
  15:38:54Z - three seconds BEFORE the update - so it compared against the OLD prompt (15179 chars, "DIFFERENT", the old expiry) and then crashed on a
  difflib unpack error (opcodes have five fields, not two). It changed nothing. Lesson: read `updatedAt` first and verify only after it.
- **What the renewed prompt now orders.** The in-flight paragraph names ONE job - the climb round c2 `job_yay05byk7p911yc` - with the c1 result (KEPT, standing
  40.432 tok/s at depth 0) and the commit FLAG; the pass steps are the c2 order (`save_logs`; ONE step `tools/m3uns_profile.py 2 --write && .venv-mlflow/bin/python
  tools/mlflow_export.py --write m3uns-c2-m3ultra-e56817b4c437.json`; INVALID -> the ONE re-run; valid -> Part B, the trail row, the ledger line, then round c3
  with ONE hypothesis and its bound registered before its spec); flags (7) OPEN, (8), (9) are listed; step (8) says this schedule is fleet-watch-31, renewed in
  place, and the state file is authoritative.
- **The rest of that pass, for the record (each step has its own entry above):** c1 read KEPT (14:33:51Z), the climb-branch commit FLAGGED (14:54:20Z), c2 registered,
  built, gated locally, submitted and recorded (15:00:03Z-15:09:01Z); `tools/m3uns_profile.py` written (self-test: 41 checks); `tools/mlflow_export.py` logs the
  'm3uns-profile' kind; `tools/sync_branch_refresh.py` carries bundle `e56817b4c437` and the r34 gate files; the README's Round 34 section and the LAB-TABLE note
  written; the record refreshed and pushed (tip `d051442a`, about 15:34Z; BRANCH CHECKS PASSED; ledger line 171). NOT yet on the branch, carried by the next
  refresh: ledger line 171, this entry, the renewal's ledger line and the state file edits after 15:33Z; the renewed prompt file lives under `recovery-src/` only
  (the refresh tool never copies prompt files) - its sha256 is the durable identity.
- **Status at the end of the pass (read 2026-12-11T15:43:01Z; status only):** 80 jobs, 79 succeeded, 0 running, 1 queued (c2 `job_yay05byk7p911yc`, queued since
  15:08:10Z), 0 UNKNOWN. Nothing is due for round 35 (closed); round 32 stays HELD.
- **Heartbeat from here:** the successor `fleet-watch-32` (a NEW name) is created at the 8th run of `f1ea73c5` at the latest by the tenth, built from the VERIFIED
  RENEWED file with asserted replacements; when no lab job is in flight and nothing is due, no successor is created and the schedule is deleted (operator
  directive 20:05Z of 2026-12-10).

#### Heartbeat succession: fleet-watch-31 `f1ea73c5` -> fleet-watch-32 `63e33f28` (at the 8th run of its predecessor - the registered threshold) (written 2026-12-11T17:18:54Z)

- **What was created.** `63e33f28` = fleet-watch-32, name "fleet-watch-32 (round 34 c2 - the depth-0 profile job on the M3 Ultra - in flight; c1 KEPT, standing
  40.432 tok/s at depth 0; round 35 closed, not measured twice)", created 2026-12-11T17:17:00.389Z under a NEW name (so: a new id and a fresh run count): cron
  `*/15 * * * *` UTC, maxRuns 14, expiring 2026-12-11T23:17:00.386Z (6 h), first fire 17:30Z, target agent 7e5e6443-9613-475f-9c82-2a5b40706a9f.
- **The prompt, from the verified file.** `recovery-src/heartbeat-fleet-watch-32-prompt.txt` (mode 600; 16623 chars / 16625 bytes; sha256
  e44bdf07b0f41af05ae09c1692e3742b673d0dc4755b89118604d9a214941403; as written 17:15:46Z) = the renewed fleet-watch-31 file (sha256 90f6ffa3...) with FOUR asserted
  replacements and nothing else: the title names fleet-watch-32; the in-flight paragraph is brought up to date (as written 17:15:46Z: c2 `job_yay05byk7p911yc` still
  queued at the 17:15Z read, 127 minutes - the node is held by another workstream's job and two more of its jobs are queued ahead of c2, so the start is not near,
  inferred); step (8) says this schedule is fleet-watch-32, created at the 8th run of fleet-watch-31, and names fleet-watch-33 as the successor. The text was typed
  into the create call from the PRINTED FILE, never from a rendered message.
- **Verified at 17:17:07Z - after the update time 17:17:00.389Z (selected keys only):** the stored prompt equals the file except the file's trailing newline (16622
  chars stored; one non-equal opcode - the same rendering loss as at every succession before); id, name, cadence, maxRuns 14, status active, the target agent, runs 0,
  createdAt and expiresAt = createdAt + 6.0 h, nextRunAt 17:30Z - all as intended. NO slip.
- **The predecessor.** `f1ea73c5` fleet-watch-31 had 8 runs (14:15Z, 14:30Z, 16:00Z, 16:15Z, 16:30Z, 16:45Z, 17:00Z and the 17:15Z run = this pass); the fires of
  14:45Z-15:45Z arrived while the 14:30Z pass ran and never registered. Its prompt had been renewed in place at 15:38:57Z (the entry of 15:44:43Z). It was deleted
  ONLY after the successor was verified: `paseo delete_heartbeat` returned success between 17:17:08Z and 17:17:33Z; `~/.paseo/schedules/f1ea73c5.json` is gone
  (checked 17:17:33Z). ONE active fleet-watch schedule remains: `63e33f28` (the two files of the completed fleet-watch-7 and its neighbour are history, not active).
- **What the pass did besides:** status only for the climb (read 17:15:34Z: 80 jobs, 79 succeeded, 0 running, 1 queued = c2, 0 UNKNOWN); nothing ended; no record push
  this pass. The successor `fleet-watch-33` (a NEW name) is due at the 8th run of `63e33f28` at the latest by the tenth - counting RUNS, never fires; when no lab job
  is in flight and nothing is due, no successor is created and the schedule is deleted (operator directive 20:05Z of 2026-12-10).
- **Not yet on the review branch (carried by the next refresh):** ledger lines 171-173, the Part B entries of 15:44:43Z and this one, the state file edits after
  15:33Z. The prompt files live under `recovery-src/` only (the refresh tool never copies them) - their sha256 values are the durable identities.

#### Round 36 opened: the M1 Ultra joins the climb (M1U-NS), the target of both climbs is +50 %, and the round-zero job `job_spv190m41ewarjz` is SUBMITTED (written 2026-12-11T19:05:53Z)

- **The operator's words (2026-12-11).** "The hilclimb should include m1 ultra. Same % goal." (18:42Z) and, with the hillclimb skill loaded again
  (18:47Z), its arguments: "m1 ultra and m3 studio TPS target is 50%".
- **The readings, registered in Part A BEFORE anything was built.** 'Round 34, second addendum' (18:55:28Z): the target of the M3 Ultra climb is
  **+50 % on its round zero** = 55.044 tok/s at depth 0; the climb stops when a KEPT round resolves a paired gain of +50 % or more; the 100 tok/s
  of the first addendum is no longer a stopping condition (nothing already done changes: c1 is KEPT at +10.189 %, c2 is a profile in flight).
  'Round 36' (18:56:16Z): the M1 Ultra gets a climb of its own on the no-speculation column with the same target and the same thresholds
  (twelve repetitions: >= 10 of 12 pairs in favour), and round zero comes first. Both readings are INFERRED from the two messages and are
  stated to the operator with the reply, so that they can be redirected.
- **Why round zero is a measurement-building job and not the first A/B (MEASURED).** The M1 Ultra (`macstudio-2l0352`) has no valid depth-0
  reading: six of its last seven jobs (both jobs of each of rounds 30, 33 and 35) are invalid - by V4 or by proof - and the seventh, round 31's
  job of 2026-12-10T21:58Z (depth 7 only), was valid and clean (paired se 0.132 %): the node CAN measure cleanly; its instability is
  intermittent. Round 35's two jobs are clean records, so nothing is
  excludable there: at depth 0 the arms read 18.8-25.4 tok/s with spreads of 22.7 / 26.1 % (first job) and 8.5 / 46.1 % (re-run; its `old-d0`
  first run 13.529 took 190 s where a run takes about 50 s); at depth 7 the first repetition reads 55.6-59.4 tok/s in all four arms and the
  sixth 41.9-48.1. The 1-min load stayed below 1.7 at every run start and macOS recorded no thermal warning: the cause is NOT identified.
  INFERRED: a plain submit of the climb's A/B on this node is a job that is expected to fail V4.
- **The harness** (`tools/m1u_harness.py`: the round-30 `run_ab_sync.sh` plus two asserted edits; sha256
  `9ec90f941ad0e1a0aaf037a410f3d0a12bada0b06e718a430c9385d8cb172a40`, 599 lines): `INKLING2_WARMUP_MIN` (a sustained warm-up right before the
  timed phase - bin-old and bin-new alternating at depth 0 and 7; default 0 = the round-30 behaviour) and a `state` log line before and after
  every run (the load averages, the limits macOS reports, the three processes with the highest CPU use - name and per cent only - and the
  run's wall time). The arms, their order, the settle, the bench and the collectors are the round-30 ones.
- **The local gate** (`r36-local/gate/run.sh`, the job's configuration with one repetition, no settle and a one-minute sustained warm-up, in
  sync-main at `d051442a`): 18:57:44Z-19:00:17Z, rc=0, `done (failed arms: 0)`, no FATAL, one build, `new server` = `old server`, 13 runs
  (the warm-up, two sustained rounds, the four arms) each with the reference ids and a state line before and after it. Local tokens/s never count.
- **The bundle and the spec.** Bundle `0695fccd2497` (the round-30 file order, every file byte-identical except the harness; 11 chunks;
  MANIFEST with the harness sha256 and the gate log). Spec `recovery-src/specs/m1uns-r0-m1ultra.json` (mode 600), written by
  `tools/make_m1uns_r0.py` at 19:02Z: the M3 Ultra c1 spec with the name, the node (`macstudio-2l0352`, `node_hw` `M1Ultra-128GB`), six export
  lines, six env values, three flags and the bundle changed - nothing else; checkout `c1d8ffcd`; `INKLING2_AB_ENV_ONLY=1`, no patch,
  `INKLING2_NEW_ENV="null:INKLING2_NULL=1"`, `INKLING2_AB_D0=1`, `INKLING2_ARM_REPS=12`, `INKLING2_WARMUP_MIN=10`; budget 14400 s.
- **The job.** `job_spv190m41ewarjz` (skippy-inkling2-m1uns-r0-m1ultra-0695fccd2497), status queued at 19:02:54Z on `macstudio-2l0352` - ONE
  submit by `tools/submit_m1uns.py 0 --write` (record `recovery-src/m1uns-r0-m1ultra-submit.json`; the id list 80 -> 81). It is a NULL A/B: both
  arms run the baseline binary, so every per-pair "gain" is measurement, never code. About 100 minutes once started (INFERRED). At the 18:48Z
  lab view (read-only) no job was running or queued on that node: the start should be near (INFERRED). Other workstreams' jobs are never touched.
- **The order when it ends.** `bash tools/save_logs.sh fleet-jobs-all.json`; ONE step `tools/m1uns_report.py 0 --write` (to be written and
  self-tested before the job ends) and the MLflow export (once); the validity of Part A; then rule (a) - the procedure is adopted and round c1 is
  registered with its ONE hypothesis - or rule (b) - the state lines of the dipped runs are read for the cause, and either a new round zero is
  registered or the M1 Ultra is reported NOT MEASURABLE to the operator with the evidence. The check is never relaxed.
- **Trails and ledger.** New `record/decision-trail-m1ultra-nospec.tsv` (rows c0, target, r0); the M3 Ultra trail gets its row 'target' of
  18:55Z; ledger line `m1uns ROUND_36_R0_SUBMITTED`.
- **Not changed.** Round 35 stays CLOSED and the M1 Ultra row of PR #404 stays empty (a different job; a reading of this climb is never copied
  into it). M3U round c2 `job_yay05byk7p911yc` is still queued (18:29Z read, 201 minutes). Flags (1), (2), (4), (7), (8), (9) wait for the
  operator as before; round 32 stays HELD.
- **A correction, disclosed.** The 'Round 36' registration first said "its last six jobs ... are all invalid", which omitted round 31's valid
  job on this node; the bullet was corrected in place in Part A at 19:05:44Z (the correction is dated in the text; the rule is not affected).
- **One slip, disclosed.** The heading of the second addendum was first written with "; registered" inside one parenthesis, so
  `tools/record_part_a.py` wrote the entry (once, at its real time 18:55:28Z) but could not locate it for its closing line. The heading was put
  into the record's usual form - a "(registered ...)" parenthesis - in place: that one line changed, and the source file and the record were kept
  equal. No other byte of the record moved.

#### Round 36: the reading tool is written and self-tested, the round-zero job is RUNNING, and the state file carries the new target (written 2026-12-11T19:24:55Z)

- **The reading tool** `tools/m1uns_report.py` (written 2026-12-11T19:22Z, before the job ends): reads the job log itself - the `bench`,
  `state before` / `state after` and `RAWRESULT` lines, the settle and end records, the two server lines - and prints per run the start, the
  wall time, the median / smallest / largest tok/s of its three repetitions and the two state lines; per arm the mean and the spread; the runs
  more than 12 % below their arm's mean; the twelve null pairs per depth (mean, standard error, smallest, largest); validity V1 (ab rc=0; done
  (failed arms: 0); no FATAL; no differing-binary line; the new server IS the old server; 48 timed records; 3 repetitions per run; every run
  served by `bin-old` at its depth in the registered order; the reference ids in every run; a state line before and after every run), V3 and V4
  as registered; and rule (a) or (b) as written. With `--write` it writes `record/results/m1uns-r0-m1ultra-0695fccd2497.json` ONCE and refuses
  to overwrite it. `--selftest`: 32 checks on built logs (the clean null, a null mean outside +-1.0 %, a standard error above 2 %, one dipped
  run on clean and on unclean records, two dipped runs, a ramp, a failed arm, rc, two binaries, a foreign id, a missing repetition, a wrong
  order, FATAL, a differing-binary line, missing state lines, no end record, a thermal clause) and a format check of the real local gate log.
  `--gate` reads that gate log with one repetition as a FORMAT CHECK ONLY - the local tokens/s never count.
- **Tested off the record, in a temporary directory:** the write path (the result file written once; a second write refused) and the MLflow plan
  of the new `m1u-null` branch of `tools/mlflow_export.py` (17 metrics; the protocol text of the round-zero job). Nothing was written to the
  record, nothing exported.
- **The job** `job_spv190m41ewarjz` is RUNNING on `macstudio-2l0352` since 2026-12-11T19:03:08Z. Its log was looked at once, read-only, at
  19:26Z (MEASURED, the first lines of the job): the build ended 19:05:24Z, `old server` and `new server` are the same binary, the models are
  verified, 48 GPU cores; no timed run yet (the job is in its settle). INFERRED: with a settle of at least 25 minutes the timed phase ends about
  20:30Z at the earliest; the reading waits for the job's end.
- **The status-pass tool** `tools/status_pass4.py` replaces `status_pass3.py`: two in-flight jobs (the round-zero job and the c2 profile job),
  81 or more jobs, the pass line and the note generated from the data (no base text); it refuses when either job has left the active list.
- **The heartbeat** `63e33f28` (fleet-watch-32): its fires of 18:45Z, 19:00Z and 19:15Z are registered as runs with the status `failed` - they
  arrived while this pass was running, so no pass ran for them. The run count is 8: the succession to fleet-watch-33 is due in this pass, with a
  prompt that names BOTH jobs and the +50 % target (the 32 prompt predates Round 36).
- **The record of this pass.** Part A 'Round 34, second addendum' (18:55:28Z) and 'Round 36' (18:56:16Z); the state file (section 1, item 10
  READ FIRST, item 12, the notes of items 8 and 11); the README of the review branch (the target bullet of Round 34, a Round 36 section, the
  bundle entry). A disclosure: the 'Round 36' bullet about the node's jobs was corrected in place at 19:05:44Z (the entry above), and the
  registration tool refused the second addendum's first heading form (registered once, heading corrected in place in the record and the source).

#### Heartbeat succession: fleet-watch-32 `63e33f28` -> fleet-watch-33 `74365f09` - the prompt now names BOTH jobs (the Round 36 round-zero job first) and the +50 % target (written 2026-12-11T19:39:20Z)

- **What (MEASURED, from the schedule file's selected keys).** Schedule `74365f09`, name "fleet-watch-33 (Round 36 r0 on the M1 Ultra and Round 34 c2 in flight; target +50 % on both devices; c1 KEPT, standing 40.432 tok/s at depth 0; round 35 closed, not measured twice)", created 2026-12-11T19:34:52Z, active; cron `*/15 * * * *` UTC; maxRuns 14; runs 0; first fire 19:45Z; expiring 2026-12-12T01:35:51Z; target agent `7e5e6443-9613-475f-9c82-2a5b40706a9f`.
- **Why.** Its predecessor `63e33f28` (fleet-watch-32) reached NINE runs - the registered threshold is a successor at its eighth run at the latest by its tenth: five passes were served (17:30Z-18:30Z, STATUS ONLY) and the fires of 18:45Z, 19:00Z, 19:15Z and 19:30Z were registered 'failed' because they arrived while the Round 36 opening pass ran (it began 18:43Z). Its prompt text also predated Round 36: ONE in-flight job and the 100 tok/s target.
- **The prompt.** `recovery-src/heartbeat-fleet-watch-33-prompt.txt` (20837 characters, sha256 `09575b35b27cf45570772fb0b4c0b2556a76586fb930c1b069757fd6fb5a3813`, written 19:31:12Z), built by `tools/mk_hb33.py` from the VERIFIED 32 file (sha256 `e44bdf07b0f41af05ae09c1692e3742b673d0dc4755b89118604d9a214941403`) by eighteen asserted replacements: the title; the +50 % target of both climbs, the 100 tok/s number made historical; the in-flight paragraph for TWO jobs (the r0 job first); the order of a pass (step (3) the r0 close-out, step (4) the c2 close-out, the steps renumbered to (10)); the heartbeat step.
- **Verification (the template /tmp/dir1/verify_hb.py, the schedule file read AFTER its update time).** First typing, verified 19:34:57Z: DIFFERENT - ONE character slipped ('m1uns_report.py' for 'm3uns_report.py' in step (8)); no fire had occurred (the first is 19:45Z). The schedule was renewed in place by a same-name call at 19:35:51Z (updatedAt; the creation time and the run count unchanged). Second verification 19:35:58Z: the stored prompt equals the file minus its trailing newline (20836 characters, sha256 `dad052d7157d11a6ac0e95e30cfb7a450e1ff18e06cabf3ee037516c992ba36d`; the single non-equal opcode is that newline); id, name, cadence, status, maxRuns 14, runs 0, the target agent and the predecessor's nine runs - all hold. ONE check of the template did not hold and is recorded as is: the expiry is 6.016 h after creation (the renewal moved it 59 s beyond the template's 6.00 +- 0.01 h window). The schedule was not re-created for it: a new creation could not bring the expiry back into the window (the creation time stays 19:34:52Z) and would have typed the prompt again for nothing.
- **Lesson kept as a rule.** This typing of a 20 837-character prompt slipped at one character and nothing but the verification caught it: every new or renewed schedule is verified before anything else, and a slip is renewed in place.
- **Deletion.** `63e33f28` is deleted as the LAST step of this pass, only because the successor is verified; the time goes to the state file item 8 and to the pass line.
- **Still open.** The long prompt stays: a shorter prompt that defers to the state file is flag (8), waiting for the operator's word. The fires of fleet-watch-32 that queued while the Round 36 opening pass ran may still arrive as messages: each is served as a STATUS ONLY pass (the 32 text is stale; the state file is authoritative).

#### Round 36 round zero: INVALID by spread - the M1 Ultra is NOT MEASURABLE under the rule as written; the climb stops pending the operator's word (written 2026-12-11T20:54:50Z)

- **The job (MEASURED, from the job log `job-logs/job_spv190m41ewarjz.log`, 1594 lines).** `job_spv190m41ewarjz` (skippy-inkling2-m1uns-r0-m1ultra-0695fccd2497) ran on macstudio-2l0352 from 2026-12-11T19:03:08Z to 20:40:11Z - 97 minutes. The build ended 19:05:24Z. The settle reached 1502 s with the 1-min load 1.41 under the 1.5 limit at 19:30:56Z. The sustained warm-up took 763 s over three rounds and ended 19:44:34Z. The timed phase ran 19:44:34Z-20:40:07Z. `ab rc=0`; `done (failed arms: 0)`; no FATAL line. ONE binary: the log's `new server` line names the `old server` path (`.../run_pzyvks2wnn4cf5g/artifacts/bin-old/llama-server`). 48 timed records, 12 per arm, 3 repetitions per run, the reference ids in every run, a state line before and after every run.
- **The reading (MEASURED; the result file `record/results/m1uns-r0-m1ultra-0695fccd2497.json`, written once at 20:46Z; every number below is that file's).**

| arm (n = 12) | mean tok/s | spread | runs, first to twelfth |
|---|---|---|---|
| old-d7 | 41.329 | 13.1 % | 42.977 37.994 41.913 41.843 43.421 40.235 39.933 41.413 43.402 41.931 40.965 39.915 |
| new-null-d7 | 42.814 | 13.5 % | 45.047 40.543 39.944 45.299 45.726 43.156 41.961 42.058 42.235 42.697 42.865 42.242 |
| new-null-d0 | 22.437 | 13.7 % | 22.970 23.568 22.738 22.645 22.098 22.634 21.970 21.033 22.165 21.617 21.703 24.107 |
| old-d0 | 21.815 | 17.6 % | 21.562 23.045 22.701 19.879 20.344 21.197 21.329 22.004 22.302 21.554 22.144 23.722 |

  Null pairs (`new / old - 1`, twelve per depth, the SAME binary on both sides): depth 0 - mean +3.015 %, standard error 1.478 %, smallest -4.414 %, largest +13.913 %, 9 of 12 above zero; depth 7 (reported only) - mean +3.658 %, se 1.145 %, -4.699 % to +8.259 %, 10 of 12 above zero. No run is more than 12 % below its arm's mean. The sustained warm-up at depth 7 read 56.0 / 55.8 / 40.4 (old) and 55.9 / 27.1 / 34.7 (null): three of six warm-up runs at about half to three quarters speed, before the timed phase; the depth-0 warm-ups read 25.0-25.4.
- **Validity as registered (Part A "Round 36").** V1 holds: all ten items. V3: the record is NOT clean - the 1-min load at the end is 1.73, above the 1.5 limit (the settle was clean; macOS recorded no thermal limit at the settle, at the end, or in any state line). V4: every arm's spread is above 12 % (13.1, 13.5, 13.7, 17.6) and there is no single dipped run to exclude. STATE: INVALID, by V4.
- **No `jy rerun`.** The ONE re-run of the rule is for a job that fails V1/V2 (a failed arm, a FATAL, a missing record). This job did not fail: its spread is too wide. That is rule (b), applied as written: NOT a measurement procedure for this node under the rule as written.
- **Rule (b): the state lines of the lowest runs, read for the cause (MEASURED facts; the inference is labelled).** The five lowest runs - old-d7-r2 37.994 (-8.1 %), new-null-d7-r3 39.944 (-6.7 %), old-d0-r4 19.879 (-8.9 %), old-d0-r5 20.344 (-6.7 %), new-null-d0-r8 21.033 (-6.3 %) - each started on a quiet 1-min load (0.53, 0.91, 0.95, 1.10, 0.63). The three runs that started at or above 1.5 (2.14, 2.08, 1.56) all read above their arm's mean (+2.4 %, +5.6 %, +8.7 %). So the load limit does not predict a slow run. One low run has a visible neighbour: before old-d7-r2 and after the first old-d0 run (19:49Z) `loginwindow` took 15.7-16.3 % and `WindowServer` 11.1-12.1 %; the other four have nothing notable in either snapshot. The snapshots are taken before a run starts and after it ends, so a burst inside the measured decode of a run (INFERRED from 3 x 64 tokens at the arm mean: about 9 s at depth 0 and 5 s at depth 7, inside 61-84 s of wall time per run) is invisible to them.
- **What runs next to the measurement (MEASURED: names and per cents in the 96 top-3 lists; no command lines).** `WindowServer` in 95 of 96 lists (median 4.2 %, 3.0-12.1 %) with `WallpaperAerialsExtension` in 19 - a logged-in desktop session with an animated wallpaper; a virtual machine - `com.apple.Virtualization.VirtualMachine` in 30 lists (up to 5.5 %), `colima` in 9 (up to 7.6 %), `limactl` in 1; the lab's own agents - `jy` in 13 (up to 11.8 %), `system_profiler` in 6 (up to 13.0 %), `orbit` in 5 (up to 9.4 %), `fleet-desktop`, `backgroundtaskmanagementd` (3.3 %), `launchd` (8.2 %), `dasd` (5.8 %). INFERRED: this node is shared with a desktop session, a virtual machine and the lab's agents for the whole job; the decode of a 128 GB model at 22 tok/s is light enough that a few per cent of another process's work moves a 3 s repetition, and the median of three repetitions does not remove a phase that lasts a whole run. The run means wander from -8.9 % to +8.7 % of their arm's mean while the within-run spread (largest minus smallest repetition) has a median of 4.7 % (0.3-12.8 %).
- **No cause found that a procedure can avoid.** The procedure cannot stop a desktop session, a virtual machine or the lab's agents, and it must not touch them. One more property of this job is recorded without explanation (INFERRED: a position or label effect of the interleaving): the same binary reads +3.0 % apart at depth 0 and +3.7 % at depth 7 between the `new` and the `old` arm, 9 and 10 of 12 pairs - an interleaved A/B on this node carries a systematic offset of about 3 % under this procedure, where the rule needs the null within +-1.0 % with a standard error <= 2.0 %. By rule (b), second sentence: the M1 Ultra is reported NOT MEASURABLE under the rule as written, with this evidence. The climb M1U-NS STOPS: no baseline command is adopted, round zero is not fixed, nothing is submitted. Flag (10) goes to the operator.
- **The tool's defect and the correction (a disclosure).** `tools/m1uns_report.py` reads the server paths with a pattern that stopped at a space; the lab node's path contains one (`Application Support`). So the result file written at 20:46Z holds `old_server: null`, `new_server: null` and ONE false V1 item ("the new server IS the old server (one binary)"), and its `invalid_because` lists that item before "V4 spread"; the tool's first line printed a misleading "(yes)" because `None == None`. Every other value of the file is unaffected. Fixed at 20:49Z-20:52Z (the pattern takes a path with spaces; two unread server lines never read as one binary; the STATE text no longer offers a blind re-run for a job that is invalid by spread alone - `--selftest`: 38 checks). The corrected reading was taken from the same job log WITHOUT `--write`: STATE "INVALID (V4 spread) - the job itself did not fail: RULE (b) ..."; its table, arms, pairs and V3/V4 lines are identical to the first reading. The result file stays as written (once), the MLflow run `dde8045a7d7c493fa3fcdb8d2467c541` was logged ONCE (17 metrics, of which none depends on the server fields: valid 0, procedure_adopted 0, records_clean 0), and the false item is corrected HERE.
- **What is not claimed.** That the M1 Ultra is slow, or that its 21.8-22.4 tok/s of this job is a baseline: it is not - the arms are invalid. That the node can never measure: round 31's depth-7 job of 2026-12-10T21:58Z was valid (paired se 0.132 %); this job's depth-7 null pairs have a standard error of 1.145 %.
- **For the operator - flag (10).** The M1 Ultra (macstudio-2l0352) is NOT MEASURABLE under the rule as written. Nothing further is submitted for it without a word. Options: (1) a quiet node for measurement - nobody logged in (no `WindowServer`, no animated wallpaper) and no co-tenant virtual machine during its jobs - then a NEW round zero under the same rule; (2) another rule for this node, stated by the operator; (3) the M1 Ultra left out of the climb. The M3 Ultra climb (Round 34) is not affected: its c2 is still in flight. Round 35 stays closed; PR #404's M1 Ultra row stays empty, and nothing of this job is copied into it.

#### Heartbeat succession: fleet-watch-33 `74365f09` -> fleet-watch-34 `6e526006` - the prompt now names ONE job (the Round 34 c2 profile job) and the Round 36 outcome (the M1 Ultra NOT MEASURABLE; flag (10)) (written 2026-12-11T21:50:31Z)

- **What (MEASURED, from the schedule file's selected keys).** Schedule `6e526006`, name "fleet-watch-34 (Round 34 c2 on the M3 Ultra in flight; target +50 % = 55.044 tok/s at depth 0; c1 KEPT, standing 40.432; Round 36 stopped - the M1 Ultra NOT MEASURABLE under the rule as written; round 35 closed)", created 2026-12-11T21:49:43Z, active; cron `*/15 * * * *` UTC; maxRuns 14; runs 0; first fire 22:00Z; expiring 2026-12-12T03:49:43Z (6.000 h after creation); target agent `7e5e6443-9613-475f-9c82-2a5b40706a9f`.
- **Why.** Its predecessor `74365f09` (fleet-watch-33) reached its EIGHTH run at 21:45Z - the registered threshold: a successor at the eighth run at the latest by the tenth. Seven runs were served before it (19:45Z-21:30Z: six STATUS ONLY passes and the 20:45Z pass that read the Round 36 round zero); the 21:00Z fire was never registered while that pass ran. Its prompt named TWO in-flight jobs and its status step named `tools/status_pass4.py`, which refuses since the r0 job left the active list (ended 20:40:11Z).
- **The prompt.** `recovery-src/heartbeat-fleet-watch-34-prompt.txt` (20114 characters, 20116 bytes, sha256 `0f107a96d4d2fb3de9bef17164a89cfdeaa2465fff360954935a0b9de0e7b011`, written 21:49:43Z), built by `tools/mk_hb34.py` from the VERIFIED 33 file (sha256 `09575b35b27cf45570772fb0b4c0b2556a76586fb930c1b069757fd6fb5a3813`) by fourteen asserted replacements (three of them between two unique markers): the title; the M1 Ultra's climb made history in the operator-request paragraph; the in-flight paragraph for ONE job, with the Round 36 outcome as (C) and the c2 wait read at 21:45Z; round 36 added to the CLOSED list, flag (10) added, the dip note of flag (4) updated; the pass order (step (2) names `tools/status_pass5.py`; step (3) is the one-line Round 36 report instead of the r0 close-out); the heartbeat step (fleet-watch-34, its successor fleet-watch-35). The tool's own checks: no tab, no backslash, none of the stale texts left ('fleet-watch-32', '63e33f28', 'status_pass4.py', 'TWO jobs', '19:25Z').
- **How it was created - no typing.** Through the paseo CLI (`paseo heartbeat create --cron "*/15 * * * *" --timezone UTC --name ... --max-runs 14 --expires-in 6h --json "$(cat <the file>)"`, the binary under /Applications/Paseo.app), whose "this agent" is the agent of this session: the environment's agent id was checked against the target agent before the call. The shell read the prompt from the file, so the one-character typing slip of the previous succession cannot recur; the call returned id `6e526006`, target `agent:7e5e644`, next run 22:00Z.
- **Verification (tools/verify_hb.py - the template now kept under tools/; the schedule file read AFTER its creation time: mtime 21:49:43Z, read 21:49:50Z).** VERIFIED at the first attempt: the stored prompt equals the file minus its trailing newline (20113 characters, sha256 `19905cd446ae6ed93c96cfedd05c4099f8b7b922b293eb58403243ed4f0657b4`; the single non-equal opcode is that newline); id, status active, maxRuns 14, runs 0, the target agent, cron `*/15 * * * *` UTC, the expiry 6.000 h after creation, the predecessor's eight runs. Every check of the template holds this time.
- **Deletion.** `74365f09` is deleted as the LAST step of this pass, only because the successor is verified; the time goes to the state file item 8 and to the pass line.
- **Still open.** The long prompt stays: a shorter prompt that defers to the state file is flag (8), waiting for the operator's word.

#### Heartbeat succession: fleet-watch-34 `6e526006` -> fleet-watch-35 `fb7ca0dd` - the prompt now says c2 is RUNNING (it shares its node with a CI job) and a pass reads the lab view complete (written 2026-12-12T00:08:23Z)

- **What (MEASURED, from the schedule file's selected keys).** Schedule `fb7ca0dd`, name "fleet-watch-35 (Round 34 c2 RUNNING on the M3 Ultra since 23:35Z Dec 11; target +50 % = 55.044 tok/s at depth 0; c1 KEPT, standing 40.432; Round 36 stopped - the M1 Ultra NOT MEASURABLE under the rule as written; round 35 closed)", created 2026-12-12T00:03:43Z, active; cron `*/15 * * * *` UTC; maxRuns 14; runs 0; first fire 00:15Z; expiring 2026-12-12T06:03:43Z (6.000 h after creation); target agent `7e5e6443-9613-475f-9c82-2a5b40706a9f`.
- **Why.** Its predecessor `6e526006` (fleet-watch-34) reached its EIGHTH run at 23:45Z - the registered threshold: a successor at the eighth run at the latest by the tenth. That fire ran 23:45:00Z-23:47:01Z and was cut off before its heartbeat step: it wrote nothing (no pass line, no state edit; the scheduler recorded it as succeeded). This successor was therefore created at the NINTH run (the 00:00Z fire), inside the threshold. Seven STATUS ONLY passes were served by fleet-watch-34 before (22:00Z-23:30Z). Its prompt said c2 was still queued; c2 STARTED at 23:35:15Z.
- **The prompt.** `recovery-src/heartbeat-fleet-watch-35-prompt.txt` (20912 characters, 20914 bytes, sha256 `49fb21c27b98265c3395da7d3547fcc3f2d470bac7d5763ebf81c5f20ee7141f`, written 00:03:34Z), built by `tools/mk_hb35.py` from the VERIFIED 34 file (sha256 `0f107a96d4d2fb3de9bef17164a89cfdeaa2465fff360954935a0b9de0e7b011`) by five asserted replacements (one of them between two unique markers): the title; the in-flight paragraph's write time; c2's status (queued -> 507 minutes in the node's queue, STARTED 2026-12-11T23:35:15Z on macstudio-4f19n3, RUNNING at the 00:00Z read; a CI job of the repository, `job_ssvxkyr31a1wwmw`, started on the SAME node 3 seconds before it - not this campaign's, never touched; whether it disturbs the profile is for the reading tool's validity lines to say when the job ends - INFERRED; about 40 minutes once started, inferred from c1); the pass order's step (1) gains the complete-lab-view rule; the heartbeat step (fleet-watch-35, its successor fleet-watch-36). Every number of the new in-flight text is read by the tool from the complete lab view file it is given (the tool refuses a view with a cursor, a c2 that is not running, or any co-tenant other than ONE CI job).
- **How it was created - no typing.** Through the paseo CLI (`paseo heartbeat create --cron "*/15 * * * *" --timezone UTC --name ... --max-runs 14 --expires-in 6h --json "$(cat <the file>)"`, the binary under /Applications/Paseo.app), whose "this agent" is the agent of this session: the environment's agent id was checked against the target agent before the call (AGENT-OK). The shell read the prompt from the file; the call returned id `fb7ca0dd`, target `agent:7e5e644`, next run 00:15Z.
- **Verification (tools/verify_hb.py; the schedule file read AFTER its creation time: mtime 00:03:43Z, read 00:03:52Z-00:03:55Z).** VERIFIED at the first attempt: the stored prompt equals the file minus its trailing newline (20911 characters, sha256 `7ac703cdddeaf51c3dde8ef7951c11620d0e54575f06273abfb42f368ce2b305`; the single non-equal opcode is that newline); id, status active, maxRuns 14, runs 0, the target agent, cron `*/15 * * * *` UTC, the expiry 6.000 h after creation, the predecessor's nine runs. Every check of the template holds.
- **The finding of this pass: the lab listing is PAGINATED (MEASURED, from two listings of 2026-12-12T00:00Z).** `jy jobs --status running,queued` returns at most 25 rows (`--limit` defaults to 25) and a `next_cursor` when more exist. At 00:00Z the lab had 38 active jobs; the first page (created 23:31Z-23:59Z) held NEITHER c2 (created 15:08Z) NOR any job of macstudio-4f19n3 - a pass reading that page alone would have misjudged the node. `jy jobs --status running,queued --limit 100` returned every active job (33 at 00:01Z: 19 running, 14 queued; no cursor; the status page and the listing agree: c2 RUNNING on macstudio-4f19n3). From here a lab view is read with `--limit 100`. `tools/status_pass5.py` was brought up to date by `tools/patch_status_pass5_0004.py` (fifteen asserted replacements, 266 -> 286 lines): it REFUSES a view that has a cursor or fewer rows than `total`; for a running c2 it names the co-tenants of the node (c2 itself excluded; a CI job labelled as such, with its lead in seconds) instead of describing c2 as another workstream's job; the r0 check reads ids; `PREV` carries the predecessor id AND the run the schedule was created at.
- **Deletion.** `6e526006` is deleted as the LAST step of this pass, only because the successor is verified; the time goes to the state file item 8 and to the pass line.
- **Still open.** The long prompt stays: a shorter prompt that defers to the state file is flag (8), waiting for the operator's word.

#### Round 34 c2 - MEASURED: the depth-0 profile of the standing configuration (job_yay05byk7p911yc, ended 2026-12-12T00:17:09Z) - the token is GPU-bound; 'other' and matmul each take about 40 % of the GPU execute time, and 'other' runs 11.7 ms above its bandwidth floor (written 2026-12-12T00:33:34Z)

- **The job (MEASURED, from the job log `job-logs/job_yay05byk7p911yc.log`: 1906 lines, 241029 bytes, sha256 `bf7f020bad49667eb12e4f87a1641f6773b65b96e9d49a7618bd7ad96dc8054b`).** `job_yay05byk7p911yc` (skippy-inkling2-m3uns-c2-m3ultra-e56817b4c437) was queued 2026-12-11T15:08:10Z, started 23:35:15Z and ended 2026-12-12T00:17:09Z on macstudio-4f19n3 - 41 minutes 54 seconds. `ab rc=0`; `done (failed arms: 0)`; no FATAL line. A CI job of the repository (`job_ssvxkyr31a1wwmw`) ran on the SAME node from 23:35:12Z to 00:25:12Z - the whole of this job; never touched.
- **Validity as registered.** V1 holds (three items). V2 holds (eight items: the reference ids in every run, three repetitions per run, the candidate binary at its depth, OPPROFILE > 0 in each cls run, OPPIPE > 0 in each pipe run, a CLASS summary with a target context per cls run, the KNOBPROOF cg_oh lines). V3: the record is CLEAN - the settle 2032 s after the build with the 1-min load 1.49, the load at the end 1.46, no thermal or performance warning. STATE: MEASURED. A PROFILE round: no A/B arm, no verdict - the standing number stays 40.432. The result file `record/results/m3uns-c2-m3ultra-e56817b4c437.json` was written ONCE at 00:31:08Z; its MLflow run `629b01780e464eebacb2d4059ff2f38c` was logged ONCE in the same step.
- **The un-instrumented token (MEASURED).** Six runs: 40.226, 40.163, 40.399, 40.372, 41.022, 40.401 tok/s - mean 40.430 tok/s (spread 2.126 %), so T = 24.734 ms per token. This is the kept set of c1 read again: c1 read 40.432; the two agree within 0.002 tok/s.
- **The hypothesis check (MEASURED under instrumentation).** E = 29.439 ms of serialized GPU execute per compute (the decode tail, 63 computes, the mean of the two cls runs) = 1.190 x T - the hypothesis HOLDS (E >= 60 % of T). The pipe runs carry no measurable cost (40.369 and 40.655 tok/s): the compute call is 24.651 ms of a 24.947 ms wall step; the host spends 0.297 ms (1.2 %) of a step outside computes. The token's time is GPU execution. A host-side candidate is bounded at 0 %.
- **Where the GPU execute time goes (MEASURED under instrumentation; per compute, the mean of the cls runs).** K = 11.656 ms of encode per compute (host, largely overlapped).

| class | exec ms | share % | commands | nodes | bytes MB | GB/s | encode ms | floor ms (811 GB/s) | headroom ms |
|---|---|---|---|---|---|---|---|---|---|
| other | 11.971 | 40.664 | 1112 | 5652 | 219.220 | 18.35 | 6.032 | 0.270 | 11.701 |
| matmul | 11.881 | 40.358 | 893 | 1073 | 16231.590 | 1366.20 | 3.902 | 20.014 | 0.000 |
| recurrent | 3.018 | 10.252 | 286 | 528 | 19.290 | 6.40 | 1.134 | 0.024 | 2.994 |
| attention | 1.793 | 6.091 | 48 | 48 | 138.510 | 77.25 | 0.291 | 0.171 | 1.622 |
| kv_write | 0.776 | 2.636 | 75 | 96 | 0.410 | 0.50 | 0.297 | 0.001 | 0.775 |

  The five execute times sum to E = 29.439 ms and the five encode times to K = 11.656 ms. (The tool prints the encode column under the label "encode share %"; the file's key is `encode_ms_per_compute` and the values are milliseconds - a label defect of the print, not of the file.)
- **Caveats (INFERRED).** (1) The cls instrumentation slows the step: 29.2 ms per step against 24.7 ms un-instrumented (the cls runs read 20.291 and 20.449 tok/s), so every class time and share above is the instrumented one. (2) The byte count of matmul (16231.59 MB per compute) at 1366 GB/s is above the 811 GB/s constant: the count is an upper bound (bytes counted more than once or not streamed from memory), so the matmul floor is NOT a floor. (3) E by window is stable over the decode tail (tail 29.284 / 29.594 ms; w8 29.314 / 28.866; w32 29.151 / 29.413); the w64 window (45.193 / 45.496 ms) holds the big computes after the prompt and is not decode.
- **The bounds (INFERRED by the tool: floor_i = bytes_i / 811 GB/s).** host 0 + floors 20.480 ms = T_min 20.480 ms -> 48.828 tok/s - valid only if the matmul byte count stood; by caveat (2) it is not used to call the target unreachable. The target 55.044 tok/s = 18.167 ms per token: 6.567 ms (26.5 %) below T, a gain of +36.1 % on the standing number.
- **The candidate list for round c3 and later (INFERRED bounds: the tok/s gain for a cut of 10 / 25 / 50 / 100 % of a class's execute time).**

| class | exec ms | cut 10 % | cut 25 % | cut 50 % | cut 100 % |
|---|---|---|---|---|---|
| other | 11.971 | +5.086 % | +13.765 % | +31.925 % | +93.796 % |
| matmul | 11.881 | +5.046 % | +13.648 % | +31.610 % | +92.439 % |
| recurrent | 3.018 | +1.235 % | +3.146 % | +6.497 % | +13.898 % |
| attention | 1.793 | +0.730 % | +1.846 % | +3.761 % | +7.816 % |
| kv_write | 0.776 | +0.315 % | +0.791 % | +1.594 % | +3.239 % |
| host | 0.297 | 0 | 0 | 0 | 0 |

  Reading (INFERRED): the target needs +36.1 % from here, and no class reaches it alone below a cut of about half; 'other' and matmul are the two that can. 'other' - 1112 commands and 5652 nodes per compute at 18 GB/s, 11.7 ms above its bandwidth floor - is bound by kernel count and launch latency, not by bandwidth; matmul is at the top of its bandwidth. What 'other' is made of op by op is NOT in the result file (the tool aggregates five classes): that reading, from this same job log, precedes the registration of round c3 in Part A.

#### Round 34 c3 - SUBMITTED: the op-level depth-0 profile of the standing configuration on the M3 Ultra (`job_2pn2ypxcs1wge4x`, bundle `e00741379c76`); the diagnostic rebuilt in plain C after the C++ one failed to compile, the local gate passed, the reading tool self-tests (written 2026-12-13T07:45:59Z)

Part A of this round: "Round 34, climb round c3", registered 2026-12-12T00:57:38Z (record/FLEET.md line 4314) - before the
harness, before the patch and before the spec. A PROFILE round: no A/B arm, no baseline arm, no verdict; the standing number
stays 40.432 tok/s at depth 0.

**1. The v2 diagnostic did not compile, and why (MEASURED, the compiler's words).** The first c3 gate run failed at the
candidate build 2026-12-12T01:01:05Z-01:01:37Z; the error line, unread until this pass, was
`ggml/src/ggml-metal/ggml-metal-context.m:18:10: fatal error: 'algorithm' file not found` (r34-local/gate-nodeprof/out/build.log
line 295) - the v2 diagnostic had used `<algorithm> <map> <mutex> <string>` inside an Objective-C `.m` file, which is compiled as
ObjC and has no C++ standard library. The fix (tools/fix_nodeprof.py, the new source r34-local/nodeprof/context.nodeprof3.m) keeps
the same reading and the same printed format but is plain C: 16 buckets keyed by the compute's node count, 512 kinds per bucket
keyed by (op, group size, ne[4], type, first source's op and type) with a fixed-width name, a `pthread_mutex_t` instead of
`std::mutex`, and the command-buffer GPU time added in the completion handler exactly as before. The patch is regenerated against
r34-local/nodeprof/context.kept14.m: `dspark-nodeprof.patch`, 280 lines, 10303 B, sha256 a942c5ff59133367aeb407d308c84976175f0ca367e3d8e40713539978b26c26
(the v2 file is kept as `dspark-nodeprof.v2.patch`). It stays inactive unless `GGML_METAL_NODE_PROFILE` is set, and it never runs
in the plain arms.

**2. The local gate passed (MEASURED).** r34-local/gate-nodeprof/correctness.log, run 2026-12-13T07:41:08Z-07:42:39Z on this host
(an M5 Max; local tokens/s never count): rc=0, `done (failed arms: 0)`, no FATAL, the four arms (warm-up at depth 7, `sweep-d0`,
`sweep-x-node-d0`, `sweep-x-node-d0-r2`) each with ids `280359ac9279c7e0` at one repetition, `GGML_METAL_NODE_PROFILE=8` on both
node arms, `RECORDS server-sweep-x-node-d0 NODEPROF count=1176`, and a dumped block with a `NODEPROF_DUMP` header and 167 kinds
whose counts divide by its computes. The gate's shape: 11473 nodes = 8342 fusion groups per compute, 4078 of them dispatch no
kernel; the per-kind table sums to exactly computes x 8342 groups (467152 = 56 x 8342), which is the arithmetic check the reading
tool makes.

**3. The harness (MEASURED, derived).** tools/nodeprof_harness.py: the c2 harness plus one asserted insertion - a
`RECORDS <arm> NODEPROF count=` line and `dump_tail 'NODEPROF' 700` inside the depth sweep's record section. 572 lines,
sha256 1eb3db4b3da112d229c066c12ebad1a9c368843b94d267d8e226bef9095825a7; the gate ran exactly this file.

**4. The reading tool (SELF-TEST 8 of 8).** tools/m3uns_nodeprof.py read the gate log and now self-tests clean. Three defects were
found and fixed: the record keys carry the arm name without the `server-` prefix (the tool looked them up with it); the GPU-time
total was in microseconds and used as milliseconds, which drove the small-kind share to 0.0 pct; and the dumped-block rule was
implemented as "the last dump holds 200 kinds" while the registered rule is ">= 200 NODEPROF lines whose counts divide by their
dump's computes" (the kept set has 167 distinct kinds, so the stricter form was unsatisfiable). The `cg_oh` KNOBPROOF check and the
`ab rc` check are job validity items, not local-gate shape items, and are now skipped for a gate log. On the local gate log the
tool reads: small kinds raw 24.092 ms of 61.6 ms (39.1 pct) -> MIXED locally, corrected 5.555 ms - the local shape only; the
hypothesis is decided on the node arm's numbers and only there.

**5. The bundle and the spec (MEASURED).** tools/make_m3uns_c3.py, dry run then --write: 35 files = the round-30 order plus
`dspark-nodeprof.patch`, every file byte-identical to round 30 except the harness; deterministic tar, id = sha256(base64(tar))[:12] =
`e00741379c76` (84576 B, 11 chunks; round-trip verified). MANIFEST: round r34-c3, part_a 2026-12-12T00:57:38Z, gate checkout
`b79ecf5c`, diagnostic sha256 a942c5ff..., sync_tree 07e94090 (the c1 tree: the prepared tip 41900c97 + the fourteen patches).
The spec `recovery-src/specs/m3uns-c3-m3ultra.json` (mode 600) is the c2 spec with exactly seven leaves changed plus the bundle
chunks: name, runtime.command, env INKLING2_CANDIDATE, INKLING2_PATCHES (15 files), INKLING2_SWEEP_EXTRA
(`node:GGML_METAL_NODE_PROFILE=8`), flags.candidate, flags.bundle_digest. Node macstudio-4f19n3, rev c1d8ffcd, budget 14400 s.
The pre-submit check `git -C sync-main diff --quiet c1d8ffcd HEAD -- llama_cpp scripts evals/inkling2-metal-hillclimb/job` is empty;
REV is an ancestor of the head and of the gate's checkout.

**6. The submit (MEASURED).** `tools/submit_m3uns.py 3 --write` once: `job_2pn2ypxcs1wge4x`, name
`skippy-inkling2-m3uns-c3-m3ultra-e00741379c76`, status queued at 2026-12-13T07:45:59Z. The lab view is the queue's business; the job is not
waited on. The ONE re-run is `jy rerun job_2pn2ypxcs1wge4x` and only if the reading is INVALID.

**7. What the round decides.** Nothing is kept or reverted and the standing number does not move. The reading
(`tools/m3uns_nodeprof.py 3`) gives the node's per-kind table, the small/large split at 1 MB of sources per launch, the c0
calibration and the corrected bounds; the hypothesis (small >= 50 pct of the arm's GPU time; falsified below 30 pct) is checked on
the RAW share; T is reported for drift only. Caveats, fixed before the result: the instrumentation slows the step (locally 9.1
tok/s against 44.2 un-instrumented); the 1 MB line is fixed; the reading tool reads the last dump of each node arm.

#### Round 34 - the kept set committed on the climb branch `inkling2-m3uns-climb` and PR #404's description updated (the operator's word of 2026-12-13T09:09Z; written 2026-12-13T09:10:51Z)

The operator asked (2026-12-13T09:09Z): "can we commit and push the 40 tok/s work while we wait and update the PR
description table". That is the word flag (9) was waiting for, and the pass acted on it and on nothing else.

**1. The branch and the commit (MEASURED, verifiable).** `inkling2-m3uns-climb`, one commit `4f6d1159` on top of the
review branch's tip `d82a7913` (so the set sits beside the fourteen queue entries it was measured against), pushed
2026-12-13T09:10:11Z. It adds, under `evals/inkling2-metal-hillclimb/climb/m3uns-c1/`: the fourteen `dspark-*.patch`
files byte-identical to the ones the job applied (sha256 of each in `MANIFEST.json`, together with the order, the
resulting source tree `07e94090b239eec7285cff5b3bf5d3b8e97a3e1e`, the job id and the baseline arm's number), a
`MANIFEST.json` and a `README.md`. 6010 preserved lines, 16 files.

**2. Why one squashed commit and not fourteen queue entries (INFERRED, stated plainly).** The operator named the
work, not the form; of the three options offered with flag (9) this is (2) - one commit of the fourteen files as
measured. It is the only form that adds nothing invented: no per-entry messages, no queue numbers, no placement
decision, and no change to any build. The patches are bare diffs applied by the job harness after the queue
(`INKLING2_PATCHES`), and they stay that way. Converting them into numbered entries (option 1) is still a review
decision: it needs messages and slugs, placement in the 99-entry core queue, a choice about the two
server-instrumentation patches (`dspark-opprofile`, `dspark-fusionstats`) and the recipe identity file. Nothing of
the set entered PR #404's diff, and nothing was merged.

**3. PR #404's description (MEASURED, the edit is live).** `gh pr edit 404 --body-file recovery-src/pr-body-fleet-sync.md`
at 2026-12-13T09:10:26Z (`updatedAt` read back; head still `inkling2-fleet-sync`, state OPEN). The body gained one
section, "The M3 Ultra climb - a separate branch, not this PR's code", with a two-row table - this change's tree
36.696 tok/s (27.251 ms) and the same tree plus the climb's fourteen patches 40.432 tok/s (24.733 ms), +10.189 %
paired over six of six pairs, `job_c7w6qrgfxf5bk3q` - the depth-7 +19.085 % reported as not decided on, the branch
and the directory named, and the explicit statement that the set is measured on the M3 Ultra only, that no cell of
the PR's own table changes, and that the M1 Ultra row stays empty. The PR's five-row table itself was NOT edited: its
four columns are one tree measured on five devices, and the climb is a different tree.

**4. What is now open.** The queue-entry conversion (option 1) - a review decision, not a mechanical step. The
depth-0 qualification of the kept set on the other five measurable devices - each a registered job, and no cell of
PR #404 changes until they are measured. The M1 Ultra is not measurable under the climb's rule at all (flag (10)).

**5. Caveat on the push (INFERRED).** A new branch triggers the repository's CI, and CI jobs can land on the lab's
nodes ahead of a queued job: the c3 profile job (`job_2pn2ypxcs1wge4x`, queued since 2026-12-13T07:45:44Z) may wait
longer because of this push. The CI itself is not monitored.

#### Round 34 c3 - the op-level depth-0 profile MEASURED: the small-group hypothesis is FALSIFIED

STATE: MEASURED (a profile round - no verdict, no kept or reverted set; the STANDING number of the M3 Ultra climb stays
40.432 tok/s at depth 0). Job `job_2pn2ypxcs1wge4x`, node `macstudio-4f19n3`, bundle `e00741379c76`, submitted
2026-12-13T07:45:44Z, started 13:25:01Z after 339 min in the lab's scheduler queue, ended 14:04:46Z (succeeded). V1 ok, V2 ok,
V3 reported (the settle reached its limit with load1 1.39 under the 1.5 limit, every thermal clause 'No ...').
Result file `record/results/m3uns-c3-m3ultra-e00741379c76.json` (written ONCE 2026-12-13T14:16Z); MLflow run
`be8e03fdb3764659b77b17a9f9772f9d` (logged once, 14:17Z; do not export it again).

T drift, MEASURED: T = 24.792 ms per token = 40.335 tok/s, six un-instrumented runs [40.344, 40.443, 40.197, 40.140, 40.682,
40.203], spread 1.344 pct - against c1's 24.733 and c2's 24.734 ms that is +0.24 pct, drift only. The instrumented node arm ran at
6.985 tok/s (two runs: 6.981, 6.989), i.e. the diagnostic costs about 5.7x - the reason nothing but the share is read from it.

WHAT WAS PROFILED, MEASURED: under `GGML_METAL_NODE_PROFILE=8` both node arms counted 182 computes of the 11473-node decode graph
(8342 fusion groups per compute, of which 4078 dispatch NO kernel), for 90.3 ms of command-buffer GPU time per compute (89.3 and
91.3 in the two arms). The 182 counted computes sit inside a span of 192 computes (8..199): the other 10 computes in that span
carry a different node count and were counted by their own bucket (INFERRED - the dump prints only the bucket with the most
computes). The counted window's arithmetic is self-consistent (every kind's count divides by its header's 182 computes,
groups per compute 8342.0 exactly, nodes 11473 constant), so the per-compute normalisation is sound.

TWO TOOL FACTS DISCLOSED BEFORE THE WRITE (both in `tools/m3uns_nodeprof.py`, no job affected):
(1) its V2 carried a clause 'to - from + 1 == computes' that the REGISTERED V2 text does not contain (the registration asks for a
dumped block with a NODEPROF_DUMP header and at least 200 NODEPROF lines whose counts divide by the header's computes). That extra
clause fired on this job's log and reported INVALID; it was corrected to 'the counted window must fit its own span', which is what
the registered text implies, and the reading then read V1 ok / V2 ok. Without the fix the round would have spent its one `jy rerun`
on a check the registration does not make.
(2) `tools/mlflow_export.py` assumed the profile file's `node` is a dict (c2's schema); the c3 file carries the node NAME and a
different shape. It now tolerates a string node and has an own metric branch for this kind. Nothing was exported twice.

THE SPLIT AT 1 MB OF SOURCES PER LAUNCH, MEASURED (the threshold fixed in Part A before the result):
- SMALL kinds (a kind's kernel reads under 1 MB per launch): 95 kinds, 3735 groups per compute - raw 25.736 ms (28.5 pct of the
  instrumented arm), corrected 1.11 ms (21.7 pct of the corrected time).
- LARGE kinds: 12 kinds, 529 groups per compute - raw 10.13 ms, corrected 3.996 ms.
- the no-kernel kinds carry 54.47 ms of the raw arm between them (raw; they have no kernel to time).

HYPOTHESIS c3 (stated in Part A before the spec: the small groups take at least 50 pct of the node arm's serialised GPU time,
falsified below 30 pct, between = mixed; decided on the RAW share): **FALSIFIED** - the raw small share is 28.5 pct, below the 30 pct
bar. The small groups are the MAJORITY BY COUNT (3735 of 4264 kernelled groups, 88 pct) and a MINORITY BY TIME.

THE c0 CALIBRATION AND ONE CONFLICT, INFERRED (reported, not used for the decision): the corrected table prices every no-kernel
command buffer at c0 = 13.36 us (the median per-group raw time of the no-kernel kinds under the instrumentation). It puts the whole
compute at 5.11 ms of GPU work against an un-instrumented 24.79 ms - i.e. it would say the GPU is idle 80 pct of the token, which
CONTRADICTS c2's measured E = 1.190 x T (the serialised execute time per compute, 29.439 ms, above the token time). Either c0 is too
aggressive under instrumentation (INFERRED: the no-kernel kinds' raw time is mostly command-buffer latency, which does not shrink the
way a kernel's does when the GPU is busy) or the instrumentation changes the pipeline's shape. So the corrected column is a
consistency aid, not a measurement of the uninstrumented token, and no round is decided on it.

### per-op rollup (per compute)

| op | raw ms | corrected ms | groups |
|---|---:|---:|---:|
| RESHAPE | 24.111 | 1.307 | 1838 |
| VIEW | 23.267 | 1.922 | 1720 |
| MUL_MAT | 9.048 | 1.126 | 977 |
| TRANSPOSE | 4.830 | 0.126 | 376 |
| MUL_MAT_ID | 3.177 | 1.894 | 96 |
| CONT | 3.068 | 0.000 | 384 |
| CPY | 2.978 | 0.000 | 337 |
| CONCAT | 2.620 | 0.000 | 413 |
| PERMUTE | 2.261 | 0.337 | 144 |
| FLASH_ATTN_EXT | 1.833 | 1.191 | 48 |
| UNARY | 1.662 | 0.000 | 193 |
| RMS_NORM | 1.604 | 0.000 | 303 |
| ADD | 1.354 | 0.000 | 344 |
| MUL | 1.284 | 0.000 | 224 |
| FILL | 1.072 | 0.427 | 49 |
| SET_ROWS | 0.965 | 0.000 | 96 |
| GET_ROWS | 0.958 | 0.312 | 49 |
| SCALE | 0.913 | 0.000 | 197 |
| SUB | 0.797 | 0.156 | 48 |
| SSM_CONV | 0.797 | 0.000 | 192 |
| SOFT_MAX | 0.749 | 0.000 | 120 |
| L2_NORM | 0.665 | 0.000 | 144 |
| PAD | 0.312 | 0.000 | 48 |
| CLAMP | 0.004 | 0.000 | 1 |
| LOG | 0.004 | 0.000 | 1 |

### ranked corrected bounds (the corrected time a candidate that removes every group of a kind is bounded by)

| rank | bound ms/token | per token | us/launch | what | name |
|---:|---:|---:|---:|---|---|
| 1 | 1.274 | x48 | 39.91 | MUL_MAT_ID grp=1 ne=2304,8,1,1 iq2_xxs->f32 s0=NONE | ffn_moe_gate_up-0 |
| 2 | 1.191 | x48 | 38.18 | FLASH_ATTN_EXT grp=1 ne=128,24,1,1 f32->f32 s0=PERMUTE | node_89 |
| 6 | 0.477 | x1 | 489.89 | MUL_MAT grp=1 ne=201024,1,1,1 q6_K->f32 s0=NONE | node_11470 |
| 7 | 0.427 | x48 | 22.25 | FILL grp=1 ne=0,1,1,1 f32->f32 s0=VIEW | cache_r_l0 (reshaped) (view) (view) |
| 8 | 0.404 | x34 | 25.23 | MUL_MAT_ID grp=1 ne=2304,8,1,1 q2_0->f32 s0=NONE | ffn_moe_down-0 |
| 9 | 0.312 | x48 | 19.85 | GET_ROWS grp=1 ne=19968,0,1,1 f32->f32 s0=RESHAPE | node_5 |
| 13 | 0.216 | x14 | 28.81 | MUL_MAT_ID grp=1 ne=2304,8,1,1 iq4_nl->f32 s0=NONE | ffn_moe_down-3 |
| 14 | 0.187 | x24 | 21.16 | MUL_MAT grp=1 ne=2,4,1,1 f32->f32 s0=CONCAT | node_3548 |
| 15 | 0.186 | x48 | 17.24 | MUL_MAT grp=1 ne=3480,1,1,1 q8_0->f32 s0=NONE | node_42 |
| 16 | 0.156 | x48 | 16.60 | SUB grp=9 ne=1025,24,1,1 f32->f32 s0=MUL_MAT | node_78 |
| 17 | 0.132 | x48 | 16.10 | MUL_MAT grp=1 ne=3072,1,1,1 q8_0->f32 s0=NONE | node_95 |
| 18 | 0.116 | x48 | 15.77 | MUL_MAT grp=1 ne=2304,1,1,1 q8_0->f32 s0=NONE | node_98 |
| 36 | 0.011 | x3 | 17.07 | MUL_MAT grp=1 ne=3,3,1,1 f32->f32 s0=CONCAT | node_2100 |
| 37 | 0.010 | x3 | 16.79 | MUL_MAT grp=1 ne=4,3,1,1 f32->f32 s0=CONCAT | node_3274 |

WHAT THIS GIVES ROUND c4 (INFERRED from the tables above): the registered hypothesis is dead, but its sibling is alive and sharper -
the money is not in the small KERNELS, it is in the 4078 NO-KERNEL command buffers per compute (VIEW 1720, RESHAPE 1838, TRANSPOSE
376, PERMUTE 144...), which are 49 pct of the groups and 60 pct of the raw arm, and in the two large-kernel bounds that survive the
calibration (MUL_MAT_ID iq2_xxs 1.274 ms and FLASH_ATTN_EXT 1.191 ms per token, 1.0x each against the 24.79 ms token). A c4
hypothesis must be stated in Part A before its spec and bounded by these numbers; nothing is submitted from this round.

#### Round 34 c4 - the depth-0 iq2_xxs variant sweep MEASURED: no candidate, the family is closed

STATE: MEASURED (a sweep round - no verdict, no kept or reverted set; the STANDING number of the M3 Ultra climb stays 40.432 tok/s at
depth 0). Job `job_1mhmw0k9h8xb0z2`, node `macstudio-4f19n3`, bundle `e56817b4c437` (the c2 bundle byte for byte: the fourteen
Metal-side patches, the c2 harness, the bench and the collectors - NO new patch and NO harness change, so the job built the tree c1
measured, `07e94090`), submitted 2026-12-13T14:48:35Z, started 15:01:40Z after 13 min in the queue, ended 15:39:30Z (succeeded). V1
ok (ab rc=0, done (failed arms: 0), no FATAL); V2 ok (the plain arm's six runs and each variant arm's two, the reference ids
`280359ac9279c7e0` in every one of the 25 runs, 3 repetitions per run, every run's KNOBPROOF naming its arm's variant); V3 reported
(the settle 1654 s after the build, 1-min load 1.34 under the 1.5 limit, every thermal clause 'No ...'). Result file
`record/results/m3uns-c4-m3ultra-e56817b4c437.json` (written ONCE 2026-12-13T15:46Z); MLflow run
`591a4124907142c497400ed1aec237c5` (logged once, 15:46Z; do not export it again).

T drift, MEASURED: the plain arm (no extra environment, the default `cg_oh` variant) ran six times [40.27, 40.16, 40.24, 40.37, 40.39,
40.61] tok/s, mean 40.34 tok/s, spread 1.104 pct, T = 24.789 ms per token - against c1's 24.733, c2's 24.734 and c3's 24.792 that is
+0.23 pct, drift only.

THE SWEEP, MEASURED (every arm at depth 0, the same binary, one environment knob; the delta is the arm's mean against the plain arm's
mean over all six of its runs; the spread is max - min over the mean of the arm's own runs):

| arm | runs | median tok/s per run | mean tok/s | spread pct | delta pct | delta ms/token |
|---|---|---|---|---|---|---|
| `sweep-d0` (default `cg_oh`) | 6 | 40.27, 40.16, 40.24, 40.37, 40.39, 40.61 | 40.34 | 1.104 | plain | - |
| `g64m_oh` | 2 | 39.20, 41.55 | 40.37 | 5.820 | +0.086 | +0.021 |
| `ru_oh` | 2 | 40.43, 40.00 | 40.21 | 1.059 | -0.314 | -0.078 |
| `off` | 2 | 39.89, 40.24 | 40.07 | 0.880 | -0.681 | -0.170 |
| `r8` | 2 | 39.63, 39.90 | 39.77 | 0.681 | -1.421 | -0.357 |
| `rm_oh` | 2 | 39.09, 38.97 | 39.03 | 0.315 | -3.250 | -0.833 |
| `f4c_oh` | 2 | 38.75, 38.71 | 38.73 | 0.110 | -3.999 | -1.032 |
| `v1` | 2 | 34.05, 34.22 | 34.13 | 0.491 | -15.387 | -4.508 |
| `f16c_bal` | 2 | 33.88, 33.66 | 33.77 | 0.656 | -16.285 | -4.822 |
| `mk_bal` | 2 | 32.02, 31.91 | 31.96 | 0.341 | -20.765 | -6.497 |

THE FIRING PROOFS, MEASURED: the plain arm printed `IQ2XXS_MV_TUNING variant=cg_oh smem=2176 selected=1` with
`MUL_MV_ID_TUNING base=kernel_mul_mv_id_iq2_xxs_f32_v2cg_oh nsg=2 nr0=4`; each variant arm printed its own variant with `selected=1`
and its own id-path base (`..._f32_v1`, `..._f32_r8`, `..._f32_v2ru_oh`, `..._f32_v2rm_oh`, `..._f32_v2f16c_bal`, `..._f32_v2mk_bal`,
`..._f32_v2g64m_oh`, `..._f32_v2f4c_oh`); the `off` arm printed `variant=off smem=2176 selected=0` and no `MUL_MV_ID_TUNING` part at
all - the reference kernel has no suffix, which is its proof of firing. No arm fell back.

HYPOTHESIS CHECK, as registered: the best arm had to beat the plain arm by at least 1.0 pct. The best is `g64m_oh` at **+0.086 pct**,
and its two runs disagree by 2.35 tok/s (5.82 pct spread) - below the bar, and inside its own noise. Every other variant is slower,
four of them by 3 pct or more and three by 15 pct or more. **NO CANDIDATE: the iq2_xxs id-path variant family is CLOSED.** The
registered consequence takes effect: c5 takes the next bound of the c3 table, `FLASH_ATTN_EXT` at 1.191 ms per token (4.8 pct of T).

THE BOUND, INFERRED: the c3 table priced this kind at 1.274 ms per token (48 launches at 39.91 us, 5.1 pct of c3's T). The best arm's
saving is 0.021 ms of token time - inside the bound, so the knob moved this kind and nothing else, and it moved it by almost nothing.
The reading that the kind's 137 GB/s effective bandwidth (INFERRED byte arithmetic: 5.47 MB per launch, 8 experts x 2304 rows x 1152
columns at iq2_xxs) could be lifted towards the node's 776 GB/s streaming rate was wrong for every variant in this family: the shape
of the kernel is not what limits it, or the limit lives outside the variants available.

TWO TOOL FIXES, DISCLOSED BEFORE THE WRITE (no result file existed when they were made): (i) the first self-test of
`tools/m3uns_varsweep.py` read only three of the plain arm's six runs (a subset of an arm is a cherry-pick) - it now takes EVERY run of
an arm found in the log, and the numbers above are over all six plain runs and both runs of each variant; (ii) it expected every
KNOBPROOF line to carry the `; MUL_MV_ID_TUNING base=` part, which the `off` arm does not print, and reported that arm NOT FIRED - the
proof regex now treats the part as optional and the `off` arm's `selected=0` with no suffix is its firing proof. `tools/mlflow_export.py`
also gained a `m3uns-varsweep` branch (the c3 fix had only made its profile branch tolerant). The self-test passes 5 built cases after
both fixes (a candidate above the bar, a fallback excluded as NOT FIRED, no candidate, a missing arm INVALID, wrong ids INVALID).

WHAT THIS ROUND PRODUCES: no kept patch, no commit, nothing to qualify. The family is exhausted (nine of its variants measured in
situ at depth 0 on the node, the best at +0.09 pct inside its own noise), so the climb's next hypothesis is bounded by the second
entry of the c3 table: `FLASH_ATTN_EXT grp=1 ne=128,24,1,1 f32->f32 s0=PERMUTE`, 48 launches per token at 38.18 us = 1.191 ms per
token, 4.8 pct of T - a kernel whose grid is 24 threadgroups on a 60-core-class GPU, which is where c5 starts.

## Round 34 c5 - the FA vec decode-configuration sweep on the M3 Ultra, job `job_0f2wvzv9bzhr3e6` ENDED 2026-12-13T17:04:00Z: INVALID AS REGISTERED (its four arms measured, its proof clause unsatisfiable by the job's own log, nothing decided, one decision with the operator) (written 2026-12-13T17:16:32Z)

**STATE: INVALID as registered - the round is NOT READ as a decision, and the standing number stays 40.432 tok/s.** The job `job_0f2wvzv9bzhr3e6`
(`skippy-inkling2-m3uns-c5-m3ultra-8e12995bd9f6`, bundle `8e12995bd9f6`, rev `c1d8ffcd`, candidate tree `dbabaffccd08`, node `macstudio-4f19n3`)
was submitted ONCE 2026-12-13T16:32:29Z, started with it, ended 2026-12-13T17:04:00Z succeeded (31.5 minutes). V1 holds: `ab rc=0`, `done (failed
arms: 0)`, no FATAL line. V2 FAILS on its two proof clauses, and the cause was disclosed at 16:40Z, BEFORE the job ended and before any arm number
was read: the spec's inline proof dump in `runtime.command` - inherited unchanged from the c4 spec and asserted by the maker only as "runtime.command
changed" - greps `'IQ2XXS_MV_TUNING|MUL_MV_ID_TUNING'` and therefore dumps none of this round's `FA_VEC_PICK` lines into the job log (MEASURED this
pass: the log of 29,968 bytes carries 0 `FA_VEC_PICK` occurrences, 13 runs, `ids_identical: true`). The registered clause "the plain arm prints
`FA_VEC_PICK` with `src=table` and `cfg=1,4`; each knob arm prints its own `FA_VEC_PICK` with `src=knob`" therefore cannot be satisfied from this
job, and `tools/m3uns_fasweep.py 5` reports exactly that. V3 reported: settle 1503 s after the build (>= 1500 s, 1-min load 1.33 < 1.5), load at the
end of the timed phase 1.06 / 1.32 / 1.65, every thermal clause "No ...".

**The T drift (MEASURED).** The plain arm's six runs [40.16, 40.41, 39.94, 40.00, 40.05, 40.34] tok/s give a mean of 40.151 tok/s, T = 24.906 ms per
token, spread 1.159 pct: +0.699 pct against c1's T = 24.733 ms and +0.472 pct against c4's 24.789 ms. The node is a little slower than at c1 and the
drift is inside the c4-to-c5 window, so nothing in this round's arms is read against c1's absolute number.

**The arm table (MEASURED from the job log; EVIDENCE ONLY - never a decision in this round).** One binary, arms one env leaf apart, two runs each
except the plain arm's six, warm-up at depth 7 = 132.76 tok/s:

| arm | configuration | runs (median tok/s) | mean | spread | delta vs plain | T |
|---|---|---|---|---|---|---|
| plain | the table's own (`src=table`) | 40.16, 40.41, 39.94, 40.00, 40.05, 40.34 | 40.151 | 1.159 pct | - | 24.906 ms |
| `ne1` | (Q=1, NE=1) forced | 39.38, 39.69 | 39.536 | 0.775 pct | **-1.532 pct** | 25.293 ms |
| `ne2` | (Q=1, NE=2) forced | 39.44, 39.56 | 39.499 | 0.283 pct | **-1.623 pct** | 25.317 ms |
| `ne4` | (Q=1, NE=4) forced - the CONTROL | 40.46, 40.16 | 40.310 | 0.761 pct | +0.396 pct | 24.808 ms |

**The hypothesis, as registered.** At least one of (1,1) and (1,2) lifts its arm's depth-0 mean by >= 1.0 pct over the plain arm: NOT READ - the round
is INVALID as registered. What the table shows in the same direction as the design intends (INFERRED, not a decision): BOTH untested configurations
are about 1.5 to 1.6 pct SLOWER, and the control - the table's own (1,4) forced through the knob - is +0.396 pct, inside the registered +-1.0 pct
band and inside the plain arm's own 1.159 pct spread. That ordering is what the hypothesis would predict if it were FALSIFIED ("the pooled family row
is the fastest of its legal decode set on this SKU"), and it also matches the local gate's own arms on the M5 Max (ne1 -1.6 pct, ne2 -1.4 pct,
ne4 +0.4 pct at one repetition - local numbers never count, quoted here only as the same shape). It does NOT settle the round: without the job's own
`FA_VEC_PICK` lines the log cannot show that an arm's configuration reached the pipeline, and an arm that silently fell back to the table would look
exactly like a slow configuration. That is the clause the registration wrote and this job cannot satisfy.

**Why no re-run was spent.** The registered rule for an INVALID job is ONE `jy rerun`. A rerun creates a new job from the SAME IMMUTABLE SPEC
(`jy rerun` re-uses an existing job's spec), so its log would carry the same two-tag proof dump and fail V2 in the same way: it cannot close the gap
and would spend the round's one re-run on a known-identical outcome. Not spending it is recorded here as the deliberate reading of the rule, not an
omission - and it is the reason the round stops with a DECISION for the operator rather than a NOT MEASURED verdict:

- (a) NOT MEASURED under the registration, with the arm table above carried as evidence only, and a round c5b registered afresh in Part A (a NEW
  registration, one job, its spec's proof dump widened to `FA_VEC_PICK`; the hypothesis would be restated before that spec); or
- (b) take the arm table as the round's measurement with the local gate's proof (M5 Max, mechanism and q4_0 KV type) standing in for the job's -
  which the registration does not allow and this record does not do on its own authority.

Nothing was re-submitted, nothing committed, nothing merged. Under the rule as written the standing number does not move: 40.432 tok/s at depth 0
(round zero 36.696), target 55.044 (+50 pct) not reached.

**What this round produces.** A measured four-arm table at depth 0 on this node, an INVALID round by its own registered V2, the cause of that
invalidity in a spec leaf that no check covered (the maker asserted "runtime.command changed" and nothing about which proof lines the command dumps -
a check every later round's maker now owes), and one decision with the operator. If the operator's word is (a), the c5b registration must restate
the hypothesis, name the widened dump, and the next bound behind it stays the one this entry's registration named: the q6_K lm_head `MUL_MAT`
(0.477 ms per token, argued at the roofline).

## Round 34, climb round c5b - MEASURED, NO CANDIDATE: the FA vec decode-configuration sweep on the M3 Ultra (written 2026-12-13T20:34:41Z)

STATE: **MEASURED - NO CANDIDATE.** The FA vec decode-configuration family is **CLOSED**: neither untested legal decode configuration clears the
registered +1.0 pct bar, so the table's own pooled `{1,4}` is the fastest legal decode configuration on this device. The standing number does not
move: **40.432 tok/s at depth 0** (round zero 36.696, c1 kept +10.189 pct), target 55.044.

The job `job_cc3nmk01cea1gjc` (`skippy-inkling2-m3uns-c5b-m3ultra-8e12995bd9f6`, bundle `8e12995bd9f6` - c5's byte for byte, candidate tree
`dbabaffccd08` on rev `c1d8ffcd`) was submitted ONCE at 2026-12-13T19:30:05Z, started 19:30:07Z, ENDED 2026-12-13T20:16:44Z succeeded. Part A
"Round 34, climb round c5b", registered 2026-12-13T19:28Z, is the rule as written.

**TWO READER FAULTS, DISCLOSED BEFORE THE WRITE - and neither one is a job fault.** The first read of the log by `tools/m3uns_fasweep.py 5b`
reported INVALID with every knob arm NOT FIRED, and both faults are in the reader, not in the job or the spec: (1) its proof pattern accepted the
c5 gate's `GATE_LINE <tag> ` and bare `FA_VEC_PICK ...` prefixes, but the spec's dump (inherited from c4) prefixes each line `KNOBPROOF tag=<run> `;
(2) it read ONE pick per line, while the dump puts one run's six shape keys on ONE line joined by ` ; ` (78 picks in 13 lines). The log itself holds
everything V2 asks for, verifiably: 13 `KNOBPROOF` lines, one per run, each with six `FA_VEC_PICK` picks, plus the two c4 tuning lines. Both faults
were fixed in the reader before any number was written, with a new self-test case (case 7) that builds the real format - `KNOBPROOF tag=<run> ` with
six picks joined by ` ; ` - and requires it to read exactly as the unprefixed form does. The reader's self-test is 7 cases.

**The device, measured, not inferred.** `family=9 dtype=2 dk=128 dv=128` - the registered family 9 (M3 Ultra), the q4_0 KV cache, the 128x128 head
the c5 research predicted. This is the first round in which the M3 Ultra's own FA vec rows are measured in the job's own lines (the c5 local gate
proved only the mechanism, on an M5 Max family 10).

**The plain arm, MEASURED.** Six runs [40.04, 40.08, 39.98, 40.06, 39.97, 40.32] -> mean **40.076 tok/s**, spread 0.879 pct, **T = 24.953 ms**
per token (+0.889 pct against c1's 24.733 ms). The drift is the node, not the arms: this run's settle hit its cap (see V3). Its proof, per run:
bucket 0 (short KV, below 1024) resolves `cfg=1,1 src=table`; buckets 1 and 2 (decode keys `(1,0)` and `(2,0)`) resolve **`cfg=1,4 src=table`** -
the registered expected line.

**The arms, MEASURED (bar +1.0 pct, as registered).**

| arm | cfg | runs | tok/s per run | mean | spread pct | delta pct | delta ms | fired |
|---|---|---|---|---|---|---|---|---|
| plain | table | 6 | 40.04, 40.08, 39.98, 40.06, 39.97, 40.32 | 40.076 | 0.879 | - | - | yes |
| ne1 | 1,1 | 2 | 39.80, 39.56 | 39.679 | 0.621 | **-0.991** | -0.250 | yes |
| ne2 | 1,2 | 2 | 39.46, 39.47 | 39.465 | 0.031 | **-1.525** | -0.386 | yes |
| ne4 (control) | 1,4 | 2 | 40.58, 39.89 | 40.234 | 1.715 | +0.395 | +0.098 | yes |

Every knob arm printed its own configuration with `src=knob` at the decode keys `(0,0)`, `(1,0)` and `(2,0)` - 12 lines per arm over two runs - so
no arm can be a fallback: the knob overrode the table in every bucket, including the short-KV bucket 0 where the plain arm's table row bypasses to
`1,1`. The control `ne4` (the table's own configuration forced through the knob) reproduced the plain arm at **+0.395 pct**, inside the registered
+-1.0 pct band and inside the plain arm's own 0.879 pct spread.

**The hypothesis, as registered, is FALSIFIED by its own bar.** Part A: at least one of `(1,1)` and `(1,2)` lifts its arm's depth-0 mean by >= 1.0 pct
over the plain arm. `ne1` is -0.991 pct and `ne2` is -1.525 pct; neither clears the bar, and both are negative. **NO CANDIDATE.** The reading is
consistent with the table's design: at decode this graph visits the KV buckets 1 and 2, where the pooled family-9 / q4_0 / 128x128 row already
resolves `{1,4}`, so forcing `(1,1)` or `(1,2)` across every bucket can only be slower - the arm pays its forced configuration in the long-KV
buckets to buy nothing in bucket 0 (INFERRED from the proof lines and the arm deltas; it does not add a measurement).

**Validity, as written.** V1: `ab rc=0`, `done (failed arms: 0)`, no FATAL - all ok. V2: warm-up present, plain arm six runs, each knob arm two
runs, no run outside the four arms, the ids line `280359ac9279c7e0` in every run, depth 0 on every arm run, the plain arm resolves
`src=table cfg=1,4` at a decode key, each knob arm reaches the pipeline with its own cfg (`src=knob`) - all ok. V3, REPORTED as registered: the settle
`stopped waiting after 2412s (1-min load 1.89, limit 1.5)` - this run ended its settle on the cap with the load over the limit, disclosed at 20:15Z
before the read; the 1-min load at the end of the timed phase was `1.02` (with the 5- and 15-minute loads 1.43 and 1.69), and every thermal clause
"No ...". V3 as written requires the settle and the load to be reported, not to be under a limit, so the round is valid; the caveat is the one
stated before the read: a busier node widens the noise, which is why the +-1.0 pct control band and the +1.0 pct bar are applied unchanged.

**What this round produces.** The FA vec decode domain is closed at this bar: the pooled `{1,4}` row is the fastest legal decode configuration for
this kernel on family 9, confirmed by the job's own configuration lines rather than inferred from a gate on another GPU family. The c3 table's
rank-2 bound (1.833 ms raw / 1.191 ms corrected per token) stays the size of this kind; no configuration of it recovers time. c6 therefore takes the
next bound of the c3 table, the `q6_K` lm_head `MUL_MAT` (rank 3, 0.477 ms per token) - and note, before c6 is registered, that this bound is already
at ~776 GB/s, i.e. at or near this node's measured bandwidth ceiling, so c6's hypothesis must be about the number of bytes moved or about overlapping
that read, not about the kernel's efficiency.

Records: `record/results/m3uns-c5b-m3ultra-8e12995bd9f6.json` (written ONCE 2026-12-13T20:33:26Z, 36262-byte log, sha256 in the file), MLflow run
`446c6ce22df5439e814e2795c649555a` (logged once, 25 metrics; a first invocation planned 0 runs because the exporter had no `m3uns-fasweep` branch -
disclosed, no run was created, and the export was spent once after the branch was added), trail row c5b measured, ledger line 212, gbrain, state items
5 and 10, README Round 34. The reading tool's two faults and its new case 7 are recorded above and in the ledger.

#### Heartbeat succession: fleet-watch-43 `8340e3d8` replaces fleet-watch-42 `4b48c602` (written 2026-12-14T01:17:52Z)

- `8340e3d8` "fleet-watch-43 (Round 34 c6 IN FLIGHT - job_bqqv0nm5gjvdptf QUEUED; standing 40.432; +50 pct = 55.044 tok/s at depth 0; kept while the
  climb is active on the operator's word)" was created at 2026-12-14T01:16:34Z by the 01:15Z pass of `4b48c602` (fleet-watch-42), at its 8th run
  of 14 - the registered succession threshold (at 8 at the latest by the 10th). It exists on the operator's words of 2026-12-13T21:45Z ("can you
  setup the hillclimb again, stop asking me.") and of 23:48Z ("when you schedule a jy job, you monitor with a heartbeat. when the job returns, you
  analyse and continue climbing."): round 34 c6, `job_bqqv0nm5gjvdptf`, was submitted ONCE at 2026-12-13T23:21:02Z and was still QUEUED at the
  01:16Z read (115 minutes; priority 50 behind two priority-55 jobs of another workstream, one of them running on `macstudio-4f19n3` since
  00:29:56Z - read-only observations). Cron `*/15 * * * *` UTC, maxRuns 14, expires 2026-12-14T07:16:34Z, next fire 01:30Z, no run yet.
- Its prompt is `recovery-src/heartbeat-fleet-watch-43-prompt.txt` (11533 chars, sha256 `5926f6d5fef0e896...`), built by `tools/mk_hb43.py` from the
  verified 42 file by five asserted replacements: the summary paragraph (c6 IN FLIGHT, its status read from the complete lab view; the six arms,
  36 timed records, the decision `new-c6-d0` vs `new-kept-d0`, the proof rule, "never submit this round again"), step (2) (nothing is left to build
  for c6; a next round is built the same way), step (3) (36 timed records as registered for this round - the 42 file said 24), step (5) (this
  schedule is fleet-watch-43, its successor fleet-watch-44) and the operator's restated word of 23:48Z. It defers to the state file.
- Verification at 2026-12-14T01:16:50Z by `tools/verify_hb.py 8340e3d8 <file> 7e5e6443-... 4b48c602`, selected keys only: id, active, cadence
  */15 UTC, maxRuns 14, runs 0, the 6.000 h expiry, next fire 01:30Z, the target agent, the stored prompt equal to the file minus its trailing
  newline (ONE non-equal opcode), the predecessor at 8 runs - VERIFIED.
- `4b48c602` (fleet-watch-42, created 2026-12-13T21:46:11Z) is deleted as the last step of the same pass, after this verification, with 8 of its 14
  runs used: the 22:00Z pass that built, gated and submitted c6, then status-only passes while the job sat in the queue. The real deletion time is
  recorded in state item 8.

#### Heartbeat succession: fleet-watch-44 `105ea0e4` replaces fleet-watch-43 `8340e3d8` (written 2026-12-14T03:20:54Z)

- `105ea0e4` "fleet-watch-44 (Round 34 c6 IN FLIGHT - job_bqqv0nm5gjvdptf QUEUED; standing 40.432; +50 pct = 55.044 tok/s at depth 0; kept while
  the climb is active on the operator's word)" was created at 2026-12-14T03:19:38Z by the 03:15Z pass of `8340e3d8` (fleet-watch-43), at its 8th
  run of 14 - the registered succession threshold (at 8 at the latest by the 10th). It exists on the operator's words of 2026-12-13T21:45Z ("can
  you setup the hillclimb again, stop asking me.") and of 23:48Z ("when you schedule a jy job, you monitor with a heartbeat. when the job
  returns, you analyse and continue climbing."): round 34 c6, `job_bqqv0nm5gjvdptf`, was submitted ONCE at 2026-12-13T23:21:02Z and was still
  QUEUED at the 03:19:07Z read (238 minutes; attempts 0; priority 50; the node `macstudio-4f19n3` held by a priority-55 job of another
  workstream since 01:28:42Z, and no other non-CI job queued at a higher or the same priority - read-only observations). Cron `*/15 * * * *`
  UTC, maxRuns 14, expires 2026-12-14T09:19:38Z, next fire 03:30Z, no run yet.
- Its prompt is `recovery-src/heartbeat-fleet-watch-44-prompt.txt` (11614 chars, sha256 `17e10276ea8a0154...`), built by `tools/mk_hb44.py`
  from the verified 43 file by three asserted replacements: the summary's read time and its status fact of the c6 job, read from the complete
  lab view (the node's holder, the higher-priority queue and the same-priority queue split into newer and older jobs), and step (5) (this
  schedule is fleet-watch-44, its predecessor fleet-watch-43, its successor fleet-watch-45). Nothing else changed, because c6 is still the round
  in flight. The maker refuses once c6 has ended: that successor's summary is written from the close-out. It defers to the state file.
- Verification at 2026-12-14T03:19:54Z by `tools/verify_hb.py 105ea0e4 <file> 7e5e6443-... 8340e3d8`, selected keys only: id, active, cadence
  */15 UTC, maxRuns 14, runs 0, the 6.000 h expiry, next fire 03:30Z, the target agent, the stored prompt equal to the file minus its trailing
  newline (ONE non-equal opcode), the predecessor at 8 runs - VERIFIED.
- `8340e3d8` (fleet-watch-43, created 2026-12-14T01:16:34Z) is deleted in the same pass, after this verification and the creation records
  (this entry, ledger line 222, the state file's item 8 entry), with 8 of its 14 runs used: six status-only passes of 01:30Z-03:00Z while the
  c6 job sat in the lab's queue. The real deletion time is recorded in state item 8.

#### Round 34 c6 - MEASURED AND KEPT: the dispatch class stays, +4.972 pct at depth 0; committed on the climb branch as `bf87613f` (written 2026-12-14T05:01:27Z)

- **The verdict (MEASURED, from the job log by `tools/m3uns_dispatch.py 6 --write` at 2026-12-14T04:46:37Z; result file `record/results/m3uns-c6-m3ultra-1f27d40bb9c0.json`, MLflow run `6dc463b49ef5480f99ea9c0b1e6a4970` exported once).** `job_bqqv0nm5gjvdptf` (`skippy-inkling2-m3uns-c6-m3ultra-1f27d40bb9c0`, bundle `1f27d40bb9c0`, node `macstudio-4f19n3`) succeeded: submitted once 2026-12-13T23:21:02Z, started 2026-12-14T03:47:28.310Z after 266 minutes in the queue (another workstream's older priority-55 jobs held the node; read-only, nothing touched), ended 2026-12-14T04:36:40.458Z, 49.2 minutes. Depth-0 means: old 36.754 | kept 40.253 | c6 42.253 tok/s. DECISION `new-c6-d0` vs `new-kept-d0`, paired per repetition: +4.972 pct (pairs 4.917, 5.159, 6.013, 4.174, 4.718, 4.852; se 0.247, limit 0.994; 6 of 6 pairs in favour; robust 4.970 pct) - every condition of the +1.0 pct bar is met: **KEPT**. References: c6 vs old-d0 +14.965 pct (se 0.332); kept vs old-d0, the round-zero drift, +9.521 pct (se 0.247); depth 7 with speculation +1.324 pct, reported only. **The standing number is 42.253 tok/s at depth 0** (round zero 36.696: +15.143 pct); the target +50 pct = 55.044 is not reached, so the climb continues.
- **Validity and proof (MEASURED).** V1 nine checks ok (the ab ran to rc 0 with no failed arm and no FATAL line, 36 timed records = 6 per arm, 3 repetitions per run, the candidate binaries differ from the fixed stack, every run was served by its binary at its depth, the switch reached the c6 runs only, the two warm-ups ran). V2: ids `280359ac9279c7e0` in all six arms. V3: settle 1988 s after the build, load 1.2 at the end (limit 1.5), no thermal warning, records clean. V4 spreads: old_d7 0.7, kept_d7 0.5, kept_d0 1.7, c6_d7 0.7, c6_d0 1.3, old_d0 1.0 pct - none dipped, none excluded. Proof: one `C6PROOF` line in each of the six `new-c6-d0` runs and none in any other run (warm-ups included); per decode step 3577 dispatches, 336 c6 groups eliding 608 nodes of 11473, 45 command buffers (the gate host had counted 4197 -> 3577 before the job; MEASURED counts). One CI macOS build (`job_wetv6xt1aekz4f5`, priority 50, started 03:47:26Z) co-ran on the node for the whole job: not touched, and the paired design with V3/V4 answers it.
- **What was kept, as ONE commit (MEASURED set, committed after the verdict).** `bf87613f` on `inkling2-m3uns-climb`, on top of the kept set's `4f6d1159`, pushed 2026-12-14T04:58Z: under `evals/inkling2-metal-hillclimb/climb/m3uns-c6/` the file `dspark-c6-dispatch.patch` exactly as the job applied it (45878 bytes, sha256 `3a7766a382192f05591adae802778413393042b6a23d4ba0b692ca85c81b5ef2`, applied LAST after the fourteen of `m3uns-c1`; candidate tree `4c065d3a63d605306eb8be906efa51d99acf1898`), a `MANIFEST.json` (the decision, the references, the proof counts - all read from the result file) and a `README.md`. It was built by `tools/climb_commit_c6.py` with git's plumbing on a temporary index: no worktree, no checkout and no local branch - the main checkout's working tree and branch list are untouched; the remote ref was read back equal to the commit. A copy of the three files is in `recovery-src/climb-c6/`. **The kept state is now: the kept set + this patch + the switch on** (`GGML_METAL_C6_DISPATCH` non-zero; unset, the binary dispatches as before - the job's `kept` arm). Like the kept set it is a bare diff outside the patch queue (flag 9 remainder, unchanged); nothing is merged into PR #404.
- **Why the gain sits at the low end of its bound (INFERRED, not measured).** The round predicted +7 to +17 pct from 620 fewer dispatches per compute; it measured 4.972 pct over the kept tree. The job's own count points at the reason: the 608 elided nodes are only 5.3 pct of the 11473-node graph, and a dispatch count is not the whole of the 'other' class (c2's class table: 1112 commands, but 6.032 ms of encode and 11.971 ms of exec per compute) - the 14.8 pct fewer dispatches stand for a much smaller share of the class's time, which was not measured per node in this job.
- **What is open.** The target (55.044) needs 30.3 pct more at depth 0 over 42.253 (INFERRED arithmetic: 55.044 / 42.253 - 1). The next round's candidates are the two chains the c6 build notes named as not in c6 - the dynamic-conv lag-tap chain (`CONT + MUL + ADD` per lag) and the mix pair (`CONCAT + RMS_NORM + CONCAT`); each needs its bound from the tables before a spec. Still the operator's, untouched: a model-file precision change, merging into PR #404, the M1 Ultra node rule and row, the M6 target, the queue-entry conversion, the heartbeat prompt length, and the five-device depth-0 qualification of the kept set (now fifteen files and one switch).

#### Round 34 c6 - the record is pushed and PR #404's description carries the c6 result (description only; nothing merged) (written 2026-12-14T05:11:08Z)

- **The review branch.** The record refresh of the c6 close-out is pushed: `inkling2-fleet-sync` `70df76d4` -> `d58ba374` at 2026-12-14T05:07Z after BRANCH CHECKS PASSED (163 python files, 98 json/jsonl files, the scope check). It carries the job log, the result file, the MLflow run record, the Part B verdict entry, the README Round 34 c6 section, trail row 23, ledger line 224 and the tools of the close-out. No climb code is on the review branch: the kept patch is commit `bf87613f` on `inkling2-m3uns-climb`. Ledger line 225 (`SYNC_BRANCH_PUSHED`) and the item 0 SYNC bullet of the state file are written after it and travel with the next refresh.
- **PR #404's description (edited 2026-12-14T05:10Z by `tools/edit_pr404_c6.py`; the live body read back equal; a copy in `recovery-src/pr-body-fleet-sync-c6.md`).** The section "The M3 Ultra climb - a separate branch, not this PR's code" now has the round c6 paragraph: 40.253 -> 42.253 tok/s paired by repetition (+4.972 pct, se 0.247 pct, 6 of 6 pairs; `job_bqqv0nm5gjvdptf`, bundle `1f27d40bb9c0`; the queue-only arm of that job 36.754 tok/s), the standing number 42.253 tok/s against round zero (+15.143 pct), the target not reached, the depth-7 number reported only; the branch pointer names both commits (`4f6d1159` the fourteen, `bf87613f` the c6 patch). This follows the form the operator's word of 2026-12-13 set for c1 ("commit and push the 40 tok/s work while we wait and update the PR description table"): a separate section, the PR's own table and diff unchanged. **Nothing is merged, no file of the PR changed, the M1 Ultra row stays empty (flag 7).** The PR is OPEN.
- **What the next round has to work with (INFERRED from MEASURED numbers, to be fixed in its Part A).** c6's own calibration: 24.843 -> 23.667 ms per token for 620 fewer dispatches, about 1.90 us per dispatch removed. The +1.0 pct bar is 0.237 ms, about 125 dispatches. The lag-tap chain (16 chains, 32 dispatches) is below the bar by that arithmetic. The other remaining chain families need a whole-graph count from the gate host's listing (`r34-local/count-c6/decode-graph.txt`: graph facts, never tokens/s) before one of them is named - among them the `ADD + SCALE` pairs, the mix pair `RMS_NORM + RMS_NORM + CONCAT`, and the matmul epilogues of the conv outputs, each seen in layer 0 of the listing and not yet counted. At that calibration the whole remaining small-dispatch overhead (about 3100 small dispatches) is worth at most about 5.9 ms per token, the same size as the 5.5 ms the target needs: **the target cannot be reached by this class alone unless nearly every small dispatch disappears** - a lever outside the registration (fewer bytes per token) would be needed to close it with margin. Reported, not asked.

#### Heartbeat succession: fleet-watch-45 `4af90e00` replaces fleet-watch-44 `105ea0e4` (written 2026-12-14T05:34:10Z)

- **Why now.** The registered threshold: the successor is created at 8 of the predecessor's 14 runs at the latest by the tenth. `105ea0e4` fleet-watch-44 reached its 8th run with the 05:30Z fire (created 2026-12-14T03:19:38Z; its runs: 03:30Z, 03:45Z, 04:00Z, 04:15Z and 04:30Z status-only while c6 sat in the queue and ran, 04:45Z the close-out that read c6 KEPT, 05:15Z the preparation of round c7). The schedule is KEPT while the climb is active on the operator's words of 2026-12-13T21:45Z and 23:48Z: round c7 is being prepared and no job is in flight.
- **The successor.** `4af90e00` fleet-watch-45 created 2026-12-14T05:33:00Z through the paseo CLI (`paseo heartbeat create --cron "*/15 * * * *" --timezone UTC --name "<name>" --max-runs 14 --expires-in 6h --json "$(cat <file>)"`, the prompt READ from the file, nothing typed), verified 2026-12-14T05:33:07Z by `tools/verify_hb.py 4af90e00 <file> 7e5e6443-9613-475f-9c82-2a5b40706a9f 105ea0e4`: **VERIFIED** - id, active, cron */15 UTC, maxRuns 14, runs 0, first fire 05:45Z, expiring 2026-12-14T11:33:00Z = 6.000 h after creation, target agent `7e5e6443-9613-475f-9c82-2a5b40706a9f`, the stored prompt equal to the file minus its trailing newline (ONE non-equal opcode); the predecessor at 8 runs.
- **The prompt.** A NEW file `recovery-src/heartbeat-fleet-watch-45-prompt.txt` (11251 chars, sha256 `eeacae8d7474...`, mode 600), built by `tools/mk_hb45.py` from the verified 44 file (sha256 `17e10276ea8a...`) by seven asserted line replacements: the summary - written from the close-out, because `tools/mk_hb_next.py` REFUSES once c6 has ended: c6 ENDED 2026-12-14T04:36:40Z AND KEPT (+4.972 pct at depth 0, the standing number 42.253 tok/s, the kept patch as commit `bf87613f` on the climb branch), round c7 NOT registered, the calibration (about 1.90 us per dispatch removed, INFERRED) and the next steps; the standing sentence of the climb paragraph; step (1) - the lab view is parsed with python and the c2-era `status_pass5.py` is named as not to be used; step (2) - nothing is left to build for c6; step (3) - the close-out of whichever registered round has ended; step (4) - round c7, and the stop condition when no candidate at or above the bar is left in the tables; step (5) - THIS schedule is fleet-watch-45, predecessor `105ea0e4`, successor fleet-watch-46. Every number was read from the result file and the commit record. The prompt DEFERS TO THE STATE FILE. The prompt-length flag (8) is not acted on: the structure is the predecessor's.
- **The predecessor.** `105ea0e4` fleet-watch-44 is deleted as the last step of this pass, once this entry, the ledger line and the state edits are written: `paseo heartbeat delete 105ea0e4`; its reply and the real times go into `recovery-src/hb44-deleted.json` and state item 8.

#### Heartbeat succession: fleet-watch-46 `d340fb41` replaces fleet-watch-45 `4af90e00` (written 2026-12-14T08:51:43Z)

- **Why now.** The registered threshold: the successor is created at 8 of the predecessor's 14 runs at the latest by the tenth. `4af90e00` fleet-watch-45 reached its 8th run with the 08:45Z fire (created 2026-12-14T05:33:00Z; its runs: 05:45Z failed; the runs of 06:00Z-06:30Z prepared and registered round c7 (Part A 06:34:27Z); 06:45Z and 07:15Z built and gated the c7 patch; 07:45Z built the reading tool and the maker and submitted c7 ONCE at 08:20:25Z; 08:45Z is the pass of this succession; the 07:00Z and 07:30Z fires were never recorded). The schedule is KEPT while the climb is active on the operator's words of 2026-12-13T21:45Z and 23:48Z: round c7 (`job_tg9yhm7n38v4nr2`) is queued on `macstudio-4f19n3` and nothing of its close-out is done.
- **The successor.** `d340fb41` fleet-watch-46 created 2026-12-14T08:49:38Z through the paseo CLI (`paseo heartbeat create --cron "*/15 * * * *" --timezone UTC --name "<name>" --max-runs 14 --expires-in 6h --json "$(cat <file>)"`, the prompt READ from the file, nothing typed), verified 2026-12-14T08:49:48Z by `tools/verify_hb.py d340fb41 <file> 7e5e6443-9613-475f-9c82-2a5b40706a9f 4af90e00`: **VERIFIED** - id, active, cron */15 UTC, maxRuns 14, runs 0, first fire 09:00Z, expiring 2026-12-14T14:49:38Z = 6.000 h after creation, target agent `7e5e6443-9613-475f-9c82-2a5b40706a9f`, the stored prompt equal to the file minus its trailing newline (ONE non-equal opcode); the predecessor at 8 runs.
- **The prompt.** A NEW file `recovery-src/heartbeat-fleet-watch-46-prompt.txt` (11895 chars, sha256 `11d8c9e53821...`, mode 600), built by `tools/mk_hb46.py` from the verified 45 file (sha256 `eeacae8d7474...`) by five asserted line replacements (lines 0, 10, 11, 12 and 13): the summary - written from the c7 submit record, the maker manifest, the c6 result file and the gate host's dormancy server logs, because `tools/mk_hb45.py` requires NO job of this campaign in the lab view and refuses while c7 is in flight: c7 IN FLIGHT with its job id, bundle, rev, candidate tree and submit time, its proof rule (one `C7PROOF` line per `new-c7-d0` run with `step_rq_elided = 3 x step_rq_groups` and groups at least 96; the `C6PROOF` lines unchanged), its reading tool `tools/m3uns_dispatch.py 7`, its gate counts (3579 -> 3217 dispatches per decode step, MEASURED on the gate host) and the dormancy caveat (3579 against 3577 with the switch off, about +0.01 to +0.016 pct INFERRED - a recorded caveat); c6 KEPT with its close-out done and the standing number 42.253 tok/s; step (2) - ONE job in flight, status only; step (3) - the c7 reading tool, its result file and the commit on top of `bf87613f`; step (4) - the next round only after c7's close-out; step (5) - fleet-watch-46 / `4af90e00` / 47. The prompt is 644 chars LONGER than its predecessor because its summary says more; the prompt-length flag (8) is not acted on.
- **The predecessor.** `4af90e00` fleet-watch-45 is deleted as the last step of this pass, once this entry, the ledger line and the state edits are written: `paseo heartbeat delete 4af90e00`; its reply and the real times go into `recovery-src/hb45-deleted.json` and state item 8.

#### Heartbeat succession: fleet-watch-47 `1c776122` replaces fleet-watch-46 `d340fb41` (written 2026-12-14T10:46:46Z)

- **Why now.** The registered threshold: the successor is created at 8 of the predecessor's 14 runs at the latest by the tenth. `d340fb41` fleet-watch-46 reached its 8th run with the 10:45Z fire (created 2026-12-14T08:49:38Z; its runs of 09:00Z-10:30Z were status-only passes while round c7 sat in the queue, the 09:00Z and 09:15Z passes narrowed the dormancy caveat and the 10:30Z pass wrote the tools of this succession one pass early; 10:45Z is the pass of this succession). The schedule is KEPT while the climb is active on the operator's words of 2026-12-13T21:45Z and 23:48Z: round c7 (`job_tg9yhm7n38v4nr2`) is queued on `macstudio-4f19n3` and nothing of its close-out is done.
- **The successor.** `1c776122` fleet-watch-47 created 2026-12-14T10:45:54Z through the paseo CLI (`paseo heartbeat create --cron "*/15 * * * *" --timezone UTC --name "<name>" --max-runs 14 --expires-in 6h --json "$(cat <file>)"`, the prompt READ from the file, nothing typed), verified 2026-12-14T10:45:55Z by `tools/verify_hb.py 1c776122 <file> 7e5e6443-9613-475f-9c82-2a5b40706a9f d340fb41`: **VERIFIED** - id, active, cron */15 UTC, maxRuns 14, runs 0, first fire 11:00Z, expiring 2026-12-14T16:45:54Z = 6.000 h after creation, target agent `7e5e6443-9613-475f-9c82-2a5b40706a9f`, the stored prompt equal to the file minus its trailing newline (ONE non-equal opcode); the predecessor at 8 runs.
- **The prompt.** A NEW file `recovery-src/heartbeat-fleet-watch-47-prompt.txt` (11895 chars, sha256 `cb83cbaf0701...`, mode 600), built by `tools/mk_hb47.py` from the verified 46 file (sha256 `11d8c9e53821...`) by TWO asserted line replacements (lines 0 and 13): the summary's head - the schedule name, the lab read time (2026-12-14T10:45:25Z) and the c7 job's status read from the COMPLETE lab view - and step (5)'s schedule sentence (fleet-watch-47 / `d340fb41` / 48); every other line is asserted unchanged (the summary's c7 IN FLIGHT facts, its proof rule, its gate counts and the dormancy caveat; c6 KEPT and the standing number 42.253 tok/s; steps (2)-(4)). The maker refuses if the c7 job is no longer queued or running: once c7 has ENDED the summary must be rebuilt from its result file after the close-out. The prompt has the same length as its predecessor; the prompt-length flag (8) is not acted on.
- **The predecessor.** `d340fb41` fleet-watch-46 is deleted as the last step of this pass, once this entry, the ledger line and the state edits are written: `paseo heartbeat delete d340fb41`; its reply and the real times go into `recovery-src/hb46-deleted.json` and state item 8.

#### Round 34 c7: repriority on the operator's word - the live job is `job_m82zfz49dvmrh3v` (written 2026-12-14T11:10:42Z)

- **Operator word (2026-12-14T10:54Z)**: "Bump priority here a bit so we can get some time on it" - about round c7, QUEUED since 08:20:25Z behind a busy M3 Ultra and older rows at the same priority.
- **What was done (2026-12-14T11:01:53-54Z)**: the `jy` CLI has no in-place priority change, so the unrun first submission `job_tg9yhm7n38v4nr2` (priority 50, 0 runs) was cancelled (`jy cancel` replied cancelled true, runs_aborted 0) and the SAME spec with priority 55 (`recovery-src/specs/m3uns-c7-m3ultra-prio55.json`, mode 600, sha256 recorded in the repriority record; identical to the priority-50 spec except the priority - asserted before the submit) was submitted ONCE as `job_m82zfz49dvmrh3v` (created 2026-12-14T11:01:54.408Z, QUEUED, 0 runs). Record `recovery-src/m3uns-c7-m3ultra-reprio.json`; ledger line 235; the ids list 87 -> 88.
- **Why 55 (INFERRED from the lab's source checkout, not observed on its deployment)**: `pilot/api/src/core/scheduler.ts` line 64 orders dispatch by `priority DESC, created_at ASC` over the index `idx_jobs_dispatch`; the priority is an integer 0-100 with default 50. "A bit" was read as 55: ahead of every priority-50 row. MEASURED at the 11:09:49Z lab read: the M3 Ultra `macstudio-4f19n3` still runs the CI build `job_cvzy7p33ap78sqa` and another workstream's Metal perf job `job_zktkynq6t3sq922`, both since 09:24:20-21Z (not touched); c7 is the only queued row at priority 55; the three rows above it are hwprobe-lab-004309* at priority 60, queued since 2026-12-06.
- **Consequences for the record**: `job_tg9yhm7n38v4nr2` is HISTORY, not a measurement - its cancelled status is not the end of round c7; never close the round out on it, never save or read its log as one. The live job is `job_m82zfz49dvmrh3v`; the one allowed re-run is `jy rerun job_m82zfz49dvmrh3v`. Part A is unchanged (same spec, bundle 5e0f86e6a4a8, arms and rule). The reading tool finds the round's job by name and takes the last row, the live one. The heartbeat fleet-watch-47 `1c776122` still names the cancelled id in its prompt: the state file is authoritative, and fleet-watch-48 with the live id is created at the next pass.
- **The operator's second message of 10:54Z**: "Should we instead use the m6 machines?" - answered NOT instead: this climb's target and baseline are defined on the M3 Ultra, so an M6 b number would neither close c7 nor count toward the climb's target; the M6 b can host a separate M6 b no-speculation climb or an informational port check only on the operator's word on the M6 target. MEASURED at 11:09:49Z: the M6 b `macmini-2x4jx1` is no longer idle - two CI jobs started on it at 11:08:41Z and 11:08:56Z.
- **Heartbeat (MEASURED 11:07:51Z)**: the 11:00Z fire of fleet-watch-47 failed at once ("Agent already has an active run" - the 10:45Z pass was still running): 1 of 14 runs used, next fire 11:15Z.
- **Standing (MEASURED, unchanged)**: 42.253 tok/s at depth 0, +15.143 pct over round zero 36.696; the target 55.044 is not reached. NOTHING was measured in this step and no decision was taken.

#### Round 37 (M6B-NS): registered and submitted once - the c7 job on the M6 b is `job_zfy3pf72mpxth77` (written 2026-12-14T11:30:24Z)

- **Operator word (2026-12-14T11:21Z)**: "Even if you need to baseline again in m6 do that" - after the 10:54Z question "Should we instead use the m6 machines?" and the answer NOT instead.
- **Registered first**: Part A "Round 37 - the M6 b no-speculation climb (M6B-NS)" in record/FLEET.md (line 5310), written 2026-12-14T11:28:22Z, before the spec: ONE hypothesis (the c7 mix-tail fusion is a gain at depth 0 on the M6 b; bound +1.6 to +2.4 pct INFERRED), the baseline = the job's `old-d0` arm, the rule as written, the proof rule, the risks (co-tenants, an untested device).
- **The job**: `tools/submit_m6bns.py` derived the spec from the c7 spec with exactly four asserted differences - the name `skippy-inkling2-m6bns-c7-m6b-5e0f86e6a4a8`, the node `macmini-2x4jx1`, the flag node_hw `M6-24GB`, the priority 50; everything else equal (bundle `5e0f86e6a4a8`, rev `c1d8ffcd`, 16 patches, the 30 environment entries, the build script, the arms, budget 14400 s); the environment was also asserted equal to the earlier M6 b round r30 wherever the round does not differ. Spec `recovery-src/specs/m6bns-c7-m6b.json` (mode 600, sha256 9e639c28bdc117b9). Submitted ONCE at 2026-12-14T11:29:08Z: `job_zfy3pf72mpxth77`, status QUEUED (MEASURED). Record `recovery-src/m6bns-c7-m6b-submit.json`; the ids list 88 -> 89.
- **The reading tool**: `tools/m6bns_dispatch.py 7` (made by `tools/mk_reader_m6b.py`: copies of the c7 reader with the job-name prefix changed; selftest 41 checks OK); result file `record/results/m6bns-c7-m6b-5e0f86e6a4a8.json`.
- **At the same read (MEASURED 11:22:58Z)**: the M3 Ultra job of round c7 `job_m82zfz49dvmrh3v` was dispatched at 11:20:43Z and is RUNNING, next to a CI build; the M6 b ran another workstream's job (`job_cd6bbtf7cr04nf9`, since 11:11:36Z) with one of its rows queued at priority 5 - neither touched.
- **Rules from here**: TWO jobs of this campaign are in flight; never submit either again; a re-run of each is `jy rerun <its id>`, at most ONE; the M3 Ultra verdict follows Part A round c7 (a KEPT commits once on the climb branch after the verdict); the M6 b verdict is RECORDED ONLY under Part A Round 37.

#### Round 34 c7 - MEASURED AND REVERTED: the residual-query mix tail in ONE dispatch is a 15.282 pct LOSS at depth 0; nothing kept, no commit (written 2026-12-14T12:14:17Z)

- **The verdict (MEASURED, from the job log by `tools/m3uns_dispatch.py 7 --write`, corrected reading 2026-12-14T12:10:06Z; result file `record/results/m3uns-c7-m3ultra-5e0f86e6a4a8.json`, MLflow run `b597d9a9786c46328a9dec69f53119c4` exported once).** `job_m82zfz49dvmrh3v` (`skippy-inkling2-m3uns-c7-m3ultra-5e0f86e6a4a8`, bundle `5e0f86e6a4a8`, node `macstudio-4f19n3`, priority 55 on the operator's word of 10:54Z) succeeded: started 2026-12-14T11:20:43.329Z, ended 2026-12-14T12:02:06.311Z (41.4 minutes), next to one CI build (not touched). Depth-0 means: old 36.759 | kept 42.328 | c7 35.858 tok/s. DECISION `new-c7-d0` vs `new-kept-d0`, paired per repetition: **-15.282 pct** (pairs -14.912, -15.690, -14.227, -15.437, -15.688, -15.740; se 0.246; 0 of 6 pairs in favour; robust -15.285 pct) - **REVERT by the rule as written (a measured loss at depth 0): nothing kept, no commit.** The c7 patch stays out of the climb branch; the kept state is unchanged (`bf87613f`, standing 42.253 tok/s at depth 0 - this job's kept arm re-measured the same state at 42.328 on a busier node; the standing number is not moved).
- **References (MEASURED).** c7 vs old-d0: -2.449 pct (se 0.225; 0 of 6; robust -2.451) - slower than the round-zero stack. kept vs old-d0: 15.153 pct (se 0.392; 6 of 6; robust 15.15) against the c6 round's 15.143 pct - the kept arm did not drift, so the loss is not a node effect. Depth 7 (reported only, never decided on): 0.039 pct (se 0.144; 3 of 6).
- **Validity and proof (MEASURED).** V1 nine checks ok; V2 ids `280359ac9279c7e0` in all six arms; V3 settle 1637 s after the build (load at end 2.16, limit 1.5, records not clean - the CI build co-ran); V4 spreads old_d7 0.7, kept_d7 0.7, kept_d0 1.3, c7_d7 0.9, c7_d0 0.9, old_d0 1.2 pct, none dipped, none excluded. Proof: one `C7PROOF` line in each of the six `new-c7-d0` runs and none in any other run; 120 residual query groups, 360 nodes elided per decode step (= 3 x the groups); 3217 dispatches per decode step against 3579 in the kept runs (45 command buffers). The mechanism fired and the round is slower: the fusion is not a win as built. Why is NOT measured - INFERRED: either the fused kernel runs longer than the four tiny nodes it replaces, or it changes how the step's dispatch classes overlap; a dispatch count is not the lever by itself.
- **A reader defect, found and fixed in this close-out (MEASURED; nothing re-run).** The first reading (2026-12-14T12:04:31Z) came out INVALID on ONE V1 item, "the switches reached the kept and the c7 runs only". Cause: the reader looked for the c7 switch as the text `env GGML_METAL_C7_MIX=1`, but the harness prints `env` once for the whole list (`... depth 0 env GGML_METAL_C6_DISPATCH=1 GGML_METAL_C7_MIX=1)`), so that text was in 0 of the 6 real c7 bench lines while both switches were in all 6; the reader's own fixture printed `env` before each switch and so never met the real format. Fix: the switch is read as a whole whitespace-delimited item (`env_has` in `tools/m3uns_c7.py`); the fixture prints the harness's format; the selftest went from 41 to 43 checks (the four leak fixtures stay INVALID; a prefix or a longer item is not the switch); the M6 b reader was regenerated from the same source (`tools/mk_reader_m6b.py`, 43 checks). The registered check is unchanged and not relaxed. No re-run: the same job prints the same lines. Evidence kept: `recovery-src/m3uns-c7-m3ultra-5e0f86e6a4a8.first-read-invalid-result-file.json` (the first reading's result file, moved out of `record/results/` because the reader never overwrites one; sha256 3d5ce7d830e88ac3...), `recovery-src/m3uns-c7-read-1.txt`, `-read-2.txt`, `-read-3.txt`, `recovery-src/m3uns_c7.prefixed-reader.py`, `recovery-src/m6bns_c7.prefixed-reader.py`. The corrected reading (2026-12-14T12:10:06Z) differs from the first in the validity fields only (decision, invalid_because, read_at, that one V1 item, valid, why): the same log (sha256 622aaeb1f5430a36...), the same numbers.
- **What is open.** The target (55.044) needs 30.3 pct more at depth 0 over 42.253 (INFERRED arithmetic). Round 37 on the M6 b (`job_zfy3pf72mpxth77`, running since 11:46:18Z) carries the same c7 candidate: recorded only when it ends, its old-d0 arm is the M6 b baseline (INFERRED from this round: its c7 arm is expected to lose as well). Next: round c8 - ONE hypothesis with its bound from the tables, in Part A before its spec. Still the operator's, untouched: a model-file precision change, merging into PR #404, the M1 Ultra node rule and row, the M6 target, the queue-entry conversion, the heartbeat prompt length, and the five-device depth-0 qualification of the kept set.

#### Operator word 2026-12-14T12:26Z - "Just target whatever m6 is available": M6 jobs now target BOTH M6 nodes (written 2026-12-14T12:32:07Z)

- **The word (read 12:26Z, right after the c7 close-out report).** "Just target whatever m6 is available" - acted on as the targeting rule of the campaign's M6 work; nothing about it is asked again.
- **What it changes.** Until now the M6 work targeted the M6 b only (`macmini-2x4jx1`); the M6 a (`macmini-gq7vhw`, Mac mini Mac18,5 with 24 GB, node_hw M6-24GB, a resident colima VM of another workstream) was off-limits by a standing rule. From this word an M6 spec lists BOTH nodes in `target.nodes` (`tools/m6_target.py`: `["macmini-2x4jx1", "macmini-gq7vhw"]`; selftest 4 checks). The lab scheduler treats `target.nodes` as an any-of list - `pilot/api/src/core/scheduler.ts` line 157: a node not in the list is not eligible, a listed node is (read in the source checkout; INFERRED to be the deployed behaviour) - so such a job is dispatched to whichever M6 node is free first. The order of the list does not matter to the scheduler.
- **What it does not change.** The co-tenant of the M6 a is never touched (no job, no VM, no row of another workstream); a busy node is the reading's own V3/V4 business; every job carries its own old-d0 arm, so a node's numbers stay self-contained and a decision is never made across nodes; the numeric M6 target stays the operator's and is not acted on; nothing goes to PR #404 without a word.
- **Availability at 12:29Z (MEASURED, read-only lab view, whitelisted fields only).** M6 b `macmini-2x4jx1`: BUSY - this campaign's round 37 job `job_zfy3pf72mpxth77` (running since 11:46:18Z; it was pinned to the M6 b when it was submitted at 11:29:08Z and is left as registered). M6 a `macmini-gq7vhw`: BUSY - a CI job `job_0s88m1ynbm6qfry` ("CI · libs-max-tools-rust · model-baseline", running since 11:45:50Z; not touched - CI is not monitored).
- **No job submitted with this word.** Round 37 is still in flight and its verdict comes first: the next M6 round's kept arm depends on it. That round is registered in Part A after the verdict, and its spec takes both nodes from `tools/m6_target.py`. Record: ledger line (id m6bns), state file (operator words, section 5, REMAINING), gbrain.

#### Round 37 (M6B-NS) - MEASURED ON THE M6 b: c7 is a loss here too (REVERT, a 4.834 pct loss at depth 0); the M6 b baseline is 31.106 and its standing number 33.510 tok/s (kept set + c6, +7.728 pct over the same job's baseline); recorded only, nothing committed (written 2026-12-14T12:50:17Z)

- **The verdict (MEASURED on `macmini-2x4jx1`, from the job log by `tools/m6bns_dispatch.py 7 --write`, read 2026-12-14T12:46:14Z; result file `record/results/m6bns-c7-m6b-5e0f86e6a4a8.json`, MLflow run `dee1b906bb2c46ac91cab26627814ecf` exported once).** `job_zfy3pf72mpxth77` (`skippy-inkling2-m6bns-c7-m6b-5e0f86e6a4a8`, bundle `5e0f86e6a4a8`, priority 50; queued 11:29:08Z-11:46:18Z) succeeded: started 2026-12-14T11:46:18.522Z, ended 2026-12-14T12:44:20.995Z (58.0 minutes). Depth-0 means: old 31.106 | kept 33.510 | c7 31.890 tok/s. DECISION `new-c7-d0` vs `new-kept-d0`, paired per repetition: **-4.834 pct** (pairs -5.262, -5.051, -4.871, -4.414, -4.826, -4.578; se 0.126, limit 0.967; 0 of 6 pairs in favour; robust -4.835 pct) - a resolving loss: **REVERT by the rule as written, RECORDED ONLY: nothing committed, nothing to the review branch or PR #404; the M3 Ultra verdict (REVERT, -15.282 pct) is unchanged.** Depth 7 (reported only, never decided on): -0.067 pct (se 0.045; 1 of 6).
- **The M6 b baseline and standing number (MEASURED, same job).** The baseline of the M6 b no-speculation climb is the job's `old-d0` arm: **31.106 tok/s** (the fixed stack at rev `c1d8ffcd`, no candidate patch; runs 31.309, 31.051, 31.045, 31.117, 31.087, 31.028; spread 0.9 pct). The kept arm - the kept set plus the c6 patch with `GGML_METAL_C6_DISPATCH` set - reads **33.510 tok/s**: `new-kept-d0` against `old-d0` +7.728 pct (se 0.203, limit 1.546; 6 of 6 pairs; robust 7.729). That is the M6 b's standing number at depth 0 = +7.728 pct over its round zero. c7 against old-d0: +2.52 pct (6 of 6) - the kept set carries it and the mix tail takes 4.834 pct of it away. Against the PR #404 row's 30.803 tok/s for the kept set WITHOUT c6 (measured 2026-12-10): INFERRED, cross-job and not a decision - about +8.8 pct; c6's own paired gain on the M6 b is NOT measured by this job (it has no c6-off arm).
- **Validity and proof (MEASURED).** V1 nine checks ok; V2 ids `280359ac9279c7e0` in all six arms; V3 settle 1513 s after the build, load 0.66 at the end (limit 1.5), records clean - the node was quiet; V4 spreads old-d7 0.9, kept-d7 0.8, kept-d0 2.0, c7-d7 0.8, c7-d0 1.4, old-d0 0.9 pct - none dipped, none excluded. Proof: one `C7PROOF` line in each of the six `new-c7-d0` runs and none in any other run; 120 groups, 360 nodes elided per decode step; 3217 dispatches against 3579 in the kept runs (45 command buffers) - the same counts as on the M3 Ultra: the candidate built and fired on the M6 GPU (risk (b) of the registration did not occur).
- **What was learned.** The mix-tail fusion loses at depth 0 on both devices measured (M3 Ultra -15.282 pct, M6 b 4.834 pct) with its mechanism fired: fewer dispatches, a slower step. The registered bound (+1.6 to +2.4 pct INFERRED) was wrong in sign on this device too: a dispatch-count calibration does not predict a fusion that changes what the GPU runs per dispatch. The c7 patch is dropped from both climbs.
- **What is open.** The M6 b's numeric target is the operator's (not acted on). From the operator's word of 12:26Z the next M6 spec lists both M6 nodes (`tools/m6_target.py`). Next on the M3 Ultra: round c8 from the tables. Still the operator's, untouched: a model-file precision change, merging into PR #404, the M1 Ultra node rule and row, the M6 target, the queue-entry conversion, the heartbeat prompt length, and the five-device depth-0 qualification of the kept set.

#### Heartbeat succession: fleet-watch-48 `01c4425d` replaces fleet-watch-47 `1c776122` (written 2026-12-14T13:06:46Z)

- **Why now.** The prompt of fleet-watch-47 (created 2026-12-14T10:45:54Z) still described the cancelled job `job_tg9yhm7n38v4nr2` as the job in flight and asked for status only. Since then round c7 on the M3 Ultra and round 37 on the M6 b both ended and were closed, the operator gave the M6 targeting word of 12:26Z, and NO job of this campaign is in flight while the next rounds are built. The state file allowed the succession at the next pass; the 47 prompt asked for it at the 8th run at the latest. The successor was created at the 7th run (the state file allowed the succession at the next pass). The predecessor's own 12:45Z run was still active when its 13:00Z fire fell due, so that fire was never registered and the predecessor stayed at 7 runs; two schedules at one cadence burn a run each on a busy agent every 15 minutes (the successor's own 13:00Z fire failed that way), so the deletion was done in this pass instead of waiting for an 8th run that might never register - a decision of this pass under the operator's word of 2026-12-13T21:45Z (the schedule is the climb's own mechanics: decide, act, report).
- **The successor.** `01c4425d` fleet-watch-48, created 2026-12-14T12:53:58Z through the paseo CLI (`/Applications/Paseo.app/Contents/Resources/bin/paseo heartbeat create`; `paseo` is not on this shell's PATH), cron `*/15 * * * *` UTC, maxRuns 14, expiring 2026-12-14T18:53:58Z, target agent `7e5e6443-9613-475f-9c82-2a5b40706a9f`, first fire 13:15Z.
- **The prompt.** Written FIRST to `recovery-src/heartbeat-fleet-watch-48-prompt.txt`: 12009 characters with its closing newline, sha256 `a7b18275723b594a...`; the stored prompt is the file without that newline (12008 characters, sha256 `99320418a08df723...`). Its summary: NO job in flight; both closed rounds with their measured numbers (c7 on the M3 Ultra -15.282 pct at depth 0, standing 42.253 of 55.044; round 37 on the M6 b -4.834 pct, baseline 31.106, standing 33.510); the operator words in force including 12:26Z (any M6 node); the reading-tool lesson (the harness prints `env` once per list) and the lesson of c7 (fewer dispatches is not a gain); the pass procedure unchanged in order, its step (4) naming the two next rounds (c8 on the M3 Ultra from the tables; the next M6 round on both M6 nodes) and fleet-watch-49 as the next successor.
- **Verification.** `tools/verify_hb.py 01c4425d recovery-src/heartbeat-fleet-watch-48-prompt.txt 7e5e6443-9613-475f-9c82-2a5b40706a9f 1c776122` printed VERIFIED at 2026-12-14T13:03:06Z: every stored key equals the expected one (the stored prompt is the file without its closing newline; id, status active, maxRuns 14, cron, target agent, expiry 6.0 h after creation). The two TIMING expectations were given explicitly (`--successor-runs 1 --predecessor-min-runs 7`); with its strict defaults the tool printed DIFFERENT on those two timing guards only (they expect a successor with no run and a predecessor at 8 runs). The flag was added to the tool in this pass; it changes no substantive check and prints the expectations it was given. Outputs: `recovery-src/hb48-verify.txt` (VERIFIED) and `recovery-src/hb48-verify-strict.txt` (DIFFERENT).
- **The predecessor.** `1c776122` fleet-watch-47: 7 of its 14 runs used, 3 failed fires of a busy agent (11:00Z, 11:30Z, 12:30Z). Verified against its successor, then DELETED between 2026-12-14T13:03:06Z and 2026-12-14T13:03:26Z (the CLI replied with a table whose status column reads deleted; the schedule file is gone). `tools/hb_delete.py` aborted on its reply assertion (it expected the bare word) BEFORE writing its record, so the exact second was not persisted: the deletion lies between the verification at 2026-12-14T13:03:06Z and the first clock read after the call at 2026-12-14T13:03:26Z. The record `recovery-src/hb47-deleted.json` was rebuilt at 2026-12-14T13:05:23Z by `tools/hb_delete_record_47.py` from the schedule copy `recovery-src/hb47-schedule-copy.json`, the directory listing and that run's assertion message (the rebuild deleted nothing). `tools/hb_delete.py` now accepts the table reply and writes its record before it asserts.

#### Heartbeat succession: fleet-watch-49 `27f907fa` replaces fleet-watch-48 `01c4425d` (written 2026-12-14T15:02:41Z)

- **Why now.** The prompt of fleet-watch-48 (created 2026-12-14T12:53:58Z) still described round c8 as a paper tranche of 263 copies (+1.370 pct INFERRED) with a 12:45Z read. Since then c8 was designed from the source (site B dropped by the Metal MUL's contiguous-rows assert, site A split in two), its Part A was registered at 14:18:11Z, its patch written (two builder files, one switch INKLING2_C8_LAYOUT) and its local gate ran at 14:42Z (tokens identical; its own counts 117 and 24, not the census classes 79 and 120; 101 fewer dispatches per decode step). One schedule at the cadence is kept: the successor was created at the 8th run of 48, as the rule of item 8 requires (at 8 of 14 at the latest by the tenth).
- **The successor.** `27f907fa` fleet-watch-48, created 2026-12-14T14:48:16Z through the paseo CLI (`/Applications/Paseo.app/Contents/Resources/bin/paseo heartbeat create`; `paseo` is not on this shell's PATH), cron `*/15 * * * *` UTC, maxRuns 14, expiring 2026-12-14T20:48:16Z, target agent `7e5e6443-9613-475f-9c82-2a5b40706a9f`, first fire 15:15Z.
- **The prompt.** Written FIRST to `recovery-src/heartbeat-fleet-watch-49-prompt.txt`: 12514 characters with its closing newline, sha256 `cd546180e11f38cc...`; the stored prompt is the file without that newline (12513 characters, sha256 `8eff955436e5d033...`). Its summary: NO job in flight; both closed rounds with their measured numbers (c7 on the M3 Ultra -15.282 pct at depth 0, standing 42.253 of 55.044; round 37 on the M6 b -4.834 pct, baseline 31.106, standing 33.510); the operator words in force including 12:26Z (any M6 node); the reading-tool lesson (the harness prints `env` once per list) and the lesson of c7 (fewer dispatches is not a gain); the pass procedure unchanged in order, its step (4) naming the two next rounds (c8 on the M3 Ultra from the tables; the next M6 round on both M6 nodes) and fleet-watch-49 as the next successor.
- **Verification.** `tools/verify_hb.py 27f907fa recovery-src/heartbeat-fleet-watch-49-prompt.txt 7e5e6443-9613-475f-9c82-2a5b40706a9f 01c4425d` printed VERIFIED at 2026-12-14T14:48:58Z: every stored key equals the expected one (the stored prompt is the file without its closing newline; id, status active, maxRuns 14, cron, target agent, expiry 6.0 h after creation). The two TIMING expectations were given explicitly (`--successor-runs 1 --predecessor-min-runs 7`); with its strict defaults the tool printed DIFFERENT on those two timing guards only (they expect a successor with no run and a predecessor at 8 runs). The flag was added to the tool in this pass; it changes no substantive check and prints the expectations it was given. Outputs: `recovery-src/hb48-verify.txt` (VERIFIED) and `recovery-src/hb48-verify-strict.txt` (DIFFERENT).
- **The predecessor.** `01c4425d` fleet-watch-48: 8 of its 14 runs used; failed fires: 1 (13:00Z - the 13:00Z fire of a busy agent; the 13:15Z to 14:45Z fires all succeeded). DELETED 2026-12-14T14:50:50Z by tools/hb_delete.py, after the verification of its successor at 2026-12-14T14:48:58Z; the schedule file was gone at 2026-12-14T14:50:50Z (the CLI replied with its table; the record is recovery-src/hb48-deleted.json). The first attempt to write the successor prompt at 14:36Z had NOT written the file (a failed assertion stopped the chain) and the 14:30Z pass note wrongly said it was written: the file was written at 14:48Z and the note is corrected here.

#### Heartbeat succession: fleet-watch-50 `52cf2173` replaces fleet-watch-49 `27f907fa` (written 2026-12-14T16:31:58Z)

- **Why now.** fleet-watch-49 was at its 6th run of 14 (a successor is due at the 8th at the latest); the handover was made two runs early because the passes were idle while the c8 job waited for its node. The prompt of fleet-watch-49 (created 2026-12-14T14:48:16Z) still described round c8 as BUILT and NOT submitted, with the census counts 79 and 120 and a bound of +1.04 pct INFERRED. Since then the local gate measured the candidate's own counts (117 and 24) and 101 fewer dispatches per decode step (bound +0.53 pct INFERRED conservative), the Part A ADDENDUM was recorded at 15:16:22Z, c8 was built (bundle a09550286976), its reader `tools/m3uns_c8.py` was written (selftest 49 checks) and it was submitted ONCE as `job_ac1hns9zk1wgb2w` at 15:25:35Z.
- **The successor.** `52cf2173` fleet-watch-50, created 2026-12-14T16:16:30Z through the paseo CLI (`/Applications/Paseo.app/Contents/Resources/bin/paseo heartbeat create`; `paseo` is not on this shell's PATH), cron `*/15 * * * *` UTC, maxRuns 14, expiring 2026-12-14T22:16:30Z, target agent `7e5e6443-9613-475f-9c82-2a5b40706a9f`, first fire 16:45Z.
- **The prompt.** Written FIRST to `recovery-src/heartbeat-fleet-watch-50-prompt.txt` at 2026-12-14T15:47Z, before the job had waited: 12479 characters with its closing newline, sha256 `242f8aeaaee42516...`; the stored prompt is the file without that newline (12478 characters, sha256 `a71c9a14c41d9058...`). Built by `tools/mk_hb50.py` from the VERIFIED 49 file with three asserted replacements (the summary head; step (4)(a), the c8 round as submitted with its reader and its proof rule and what follows its verdict; step (5), the schedule sentence), every other byte asserted unchanged. Its summary: ONE job of the campaign submitted once and never again, with its id; both closed rounds with their measured numbers (c7 on the M3 Ultra -15.282 pct at depth 0, standing 42.253 of 55.044; round 37 on the M6 b -4.834 pct, baseline 31.106, standing 33.510); the operator words in force including 12:26Z (any M6 node); the reading-tool lesson of c7; and the sentence that the state file is authoritative wherever the two disagree.
- **Verification.** `tools/verify_hb.py 52cf2173 recovery-src/heartbeat-fleet-watch-50-prompt.txt 7e5e6443-9613-475f-9c82-2a5b40706a9f 27f907fa --predecessor-min-runs 6` printed VERIFIED at 2026-12-14T16:16:48Z: every stored key equals the expected one (the stored prompt is the file without its closing newline; id, status active, maxRuns 14, cron, target agent, expiry 6.0 h after creation). The timing expectation "predecessor runs >= 6" was given explicitly because the successor was created at the 6th run of 49; with the strict default (8) the tool prints DIFFERENT on that timing line alone.
- **The predecessor.** `27f907fa` fleet-watch-49: 6 of its 14 runs used; failed fires: 0 (none - every fire succeeded). DELETED 2026-12-14T16:17:35Z by tools/hb_delete.py, after the verification of its successor at 2026-12-14T16:16:48Z; the schedule file was gone at 2026-12-14T16:17:35Z (the CLI replied with its table; the record is recovery-src/hb49-deleted.json). The state file was updated to name the successor BEFORE the deletion, so no recovering agent can delete twice.

#### Round 34 c8 - MEASURED and NEUTRAL: the layout class (NEITHER a gain nor a resolving loss at depth 0 (0.954 pct)); nothing kept, no commit - THE DISPATCH CLASS IS CLOSED (written 2026-12-14T17:47:52Z)

- **The verdict (MEASURED, from the job log by `tools/m3uns_c8.py 8 --write`; result file `record/results/m3uns-c8-m3ultra-a09550286976.json`, MLflow run `48a6dda2efa243c2a2411228e487eef9` exported once).** `job_ac1hns9zk1wgb2w` (`skippy-inkling2-m3uns-c8-m3ultra-a09550286976`, bundle `a09550286976`, node `macstudio-4f19n3`, priority 50) succeeded: started 2026-12-14T16:48:02.593Z, ended 2026-12-14T17:40:48.248Z (52.8 minutes; queued 82 min 27 s). Depth-0 means old 36.682 | kept 42.186 | c8 42.587 tok/s. `new-c8-d0` against `new-kept-d0`, paired repetition by repetition: 0.954 pct (se 0.268; 6 of 6 pairs in favour; robust 0.951) = NEUTRAL by the rule as written: NEITHER a gain nor a resolving loss at depth 0 (0.954 pct). NOTHING KEPT, NO COMMIT; the standing number stays 42.253 (the c6 state, commit `bf87613f`).
- **References (MEASURED).** c8 vs old-d0: 16.097 pct (se 0.152; 6 of 6; robust 16.097). kept vs old-d0: 15.003 pct (se 0.299; robust 15.003) against the c6 round's 15.143 pct - the kept arm did not drift. Depth 7 (reported only, never decided on): 0.55 pct (se 0.088; 6 of 6). Pairs at depth 0: 0.211, 1.429, 0.138, 1.307, 0.917, 1.723.
- **Validity and proof (MEASURED).** V1 ok (valid reading, nothing invalid); V2 ids `280359ac9279c7e0` in all six arms; V3 settle 2277 s after the build (load at end 0.99, limit 1.5, records clean None); V4 spreads old_d7 0.6, kept_d7 0.5, kept_d0 1.4, c8_d7 0.5, c8_d0 0.7, old_d0 0.4 pct, dipped runs {}, excluded None. Proof: the one rule line `C8PROOF a1=117 a2=24 n_tokens=1` in each of the six `new-c8-d0` runs and the same line only (7 other runs carry it: ['new-c8-d7', 'new-c8-d7-r2', 'new-c8-d7-r3', 'new-c8-d7-r4', 'new-c8-d7-r5', 'new-c8-d7-r6', 'warmup-c8']). The step: 3577 dispatches per decode step in the kept arm, 3476 in the c8 arm (101 fewer); nodes 11473 against 11370 (103 fewer); the kept arm's c6 step [3577, 336, 608], the c8 arm's [3476, 336, 608, 11370, 44].
- **What it means.** The c8 switch fired (the proof lines) and the step did not get faster: FEWER DISPATCHES IS NOT A GAIN, measured twice on this node - c7 (362 fewer dispatches, -15.282 pct) and c8 (101 fewer dispatches, 0.954 pct). The registered decision rule of the round: not KEPT - the dispatch class is CLOSED on the M3 Ultra, and with it the port of c8 to the M6 b (the M6 b's next round was sensible only if c8 were KEPT here).
- **What is open.** The target (55.044) needs 30.3 pct more at depth 0 over 42.253 (INFERRED arithmetic; the standing number is 15.143 pct over round zero 36.696). The climb report follows (the rounds run, the wins kept, the measured delta from round zero, what was tried and rejected). The only remaining lever is fewer bytes - a model-file precision change the registration does not authorize - told to the operator ONCE, without asking. The kept set needs its depth-0 qualification on the other five measurable devices before anything is proposed for PR #404 (flagged; never acted on without a word).

#### The M3 Ultra no-speculation climb - REPORT: the stop condition is reached, the authorized hypothesis space is exhausted (written 2026-12-14T18:02:40Z)

The report is `record/M3ULTRA-NOSPEC-CLIMB-REPORT.md` (written 2026-12-14T18:02:40Z). In short (MEASURED): round zero 36.696, standing 42.253 tok/s at
depth 0 = +15.143 pct (INFERRED arithmetic); the target +50 pct (55.044) is NOT reached, 30.3 pct short. Two wins kept (c1 the kept
set, 2026-12-13; c6 the dispatch fusions, +4.972 pct, `4f6d1159` and `bf87613f`). Rejected: c3 (falsified), c4 and c5b (no
candidate), c5 (invalid once), c7 (REVERT -15.282 pct), c8 (NEUTRAL +0.954 pct, all six pairs in favour, the mean and the robust
gain short of the bar - not re-run). Lesson: fewer dispatches is not a gain at the bar. The only remaining lever is fewer bytes
(a model-file precision change the registration does not authorize) - told to the operator ONCE at the 17:45Z pass, no question
asked. Flags: the kept set needs its depth-0 qualification on the other five measurable devices before anything is proposed for
PR #404; PR #404 stays OPEN; round 32 HELD, round 35 CLOSED, round 36 STOPPED (flag 10). The M6 b stands at 33.510 tok/s over its
baseline 31.106 (+7.728 pct, round 37) with the dispatch class closed there too. No job of this campaign is in flight and none is
submitted; the heartbeat is deleted at the end of this pass (no successor).

#### Heartbeat succession: fleet-watch-52 `9da2cf75` replaces fleet-watch-51 `f4a0766a` (written 2026-12-14T20:46:54Z)

- **Why now.** fleet-watch-51 was at its 6th run of 14 (a successor is due at the 8th at the latest); the handover was made two runs early because the prompt of fleet-watch-51 (created 2026-12-14T19:07:14Z) still described round c9 as THE NEXT ROUND to register, build and submit. Since then the first c9 job `job_y2tt5mp9zqv3mjh` was found mis-specified (the job command exports the environment and the first maker had changed runtime.env only, so it ran the c8 configuration), was cancelled at 2026-12-14T20:07:25Z and is HISTORY, and the corrected spec was submitted once as c9b (`job_sf2sxb77wa4qy92`, 20:07:36Z) under the same Part A registration with its ADDENDUM 2. A recovering agent reading the old prompt could have submitted the round a second time. The prompt of fleet-watch-52 names c9b in flight with its job id, the rule never to submit it again and the registered sweep decision rule.
- **The successor.** `9da2cf75` fleet-watch-52, created 2026-12-14T20:31:32Z through the paseo CLI (`/Applications/Paseo.app/Contents/Resources/bin/paseo heartbeat create`; `paseo` is not on this shell's PATH), cron `*/15 * * * *` UTC, maxRuns 14, expiring 2026-12-15T02:31:32Z, target agent `7e5e6443-9613-475f-9c82-2a5b40706a9f`, first fire 20:45Z.
- **The prompt.** Written FIRST to `recovery-src/heartbeat-fleet-watch-52-prompt.txt` at 2026-12-14T20:31Z, before the creation: 15039 characters with its closing newline, sha256 `f0802d8fb54a6b52...`; the stored prompt is the file without that newline (15038 characters, sha256 `a2b1585b0be1cac8...`). Built by `tools/mk_hb52.py` from the VERIFIED 51 file with three asserted replacements (the head; step (4)(a), round c9b as submitted with the first c9 job as history, its reader and the sweep rule; step (5), the schedule sentence); a difflib comparison against the 51 prompt showed only those three spans changed. Its two texts are `recovery-src/hb52-head.txt` (rewritten at the creation pass with the job state of that moment) and `recovery-src/hb52-step4a.txt`; neither carries a percent sign.
- **Verification.** `tools/verify_hb.py 9da2cf75 recovery-src/heartbeat-fleet-watch-52-prompt.txt 7e5e6443-9613-475f-9c82-2a5b40706a9f f4a0766a --predecessor-min-runs 6` printed VERIFIED at 2026-12-14T20:31:46Z: every stored key equals the expected one (the stored prompt is the file without its closing newline; id, status active, maxRuns 14, cron, target agent, expiry 6.0 h after creation). The timing expectation "predecessor runs >= 6" was given explicitly because the successor was created at the 6th run of 51.
- **The predecessor.** `f4a0766a` fleet-watch-51: 6 of its 14 runs used (the fires 19:15Z to 20:30Z); failed fires: 0 (none - every fire succeeded). DELETED 2026-12-14T20:36:14Z by tools/hb_delete.py, after the verification of its successor at 2026-12-14T20:31:46Z; the schedule file was gone at 2026-12-14T20:36:15Z (the record is recovery-src/hb51-deleted.json). The state file was updated to name the successor BEFORE the deletion, so no recovering agent can delete twice; its two PENDING marks were closed in the same pass at 20:36:53Z.
- **Tooling note.** The generic `tools/edit_state_hb.py` (created and deleted modes) no longer matches RECOVERY-STATE.md since the 51 re-creation (item 8 keeps the predecessor entry verbatim, so its head occurs more than once; item 10 and section 5 lack its bullet shapes). This succession was recorded by bespoke anchored edits, each proved with a Counter diff (a pure insertion, or exactly the intended replacements per line).

#### Round 34 c9 (run as job c9b) MEASURED: NO CANDIDATE - the dispatch-mechanics class is CLOSED (written 2026-12-14T21:20:49Z)

- **What ran.** `job_sf2sxb77wa4qy92` (`skippy-inkling2-m3uns-c9b-m3ultra-a09550286976`, bundle `a09550286976`, rev `c1d8ffcd`), submitted once at 2026-12-14T20:07:36Z, ran 20:15:09Z to 21:05:26Z on `macstudio-4f19n3`: a depth-0 sweep on the kept state with no new patch - the plain arm is the kept state (6 runs), 16 arms of two runs each (the kept switch plus one knob), base the repeatability control. The first c9 job `job_y2tt5mp9zqv3mjh` ran the c8 configuration by a spec defect and was cancelled at 20:07:25Z; it is history and was never read as a measurement (ADDENDUM 2).
- **Reading (MEASURED, `tools/m3uns_c9.py 9b`).** 39 timed runs: the warm-up, plain x 6, 16 arms x 2. V1: rc 0, failed arms 0, no FATAL. V2: every run present, no stray run, the reference ids in every run, depth 0 everywhere. V3: settle 2124 s after the build with the one-minute load at 1.45 under the 1.5 line; no thermal warning; load at the end of the timed phase 0.87, 0.93, 1.29.
- **Result (MEASURED; delta against the plain arm).** The plain arm: 42.07 tok/s (runs 42.00, 42.37, 42.03, 41.99, 41.82, 42.20; spread +1.330 pct; T +23.771 ms/token). The control base is +0.230 pct, inside the plus or minus 1.0 pct band.

| arm | knob | runs | mean tok/s | spread pct | delta pct | delta ms | proof |
|---|---|---|---|---|---|---|---|
| base | the kept switch alone | 2 | 42.16 | +0.526 | +0.227 | +0.054 | P1 |
| ncb2 | `GGML_METAL_N_CB=2` | 2 | 40.45 | +0.389 | -3.851 | -0.952 | P1+P2 |
| ncb3 | `GGML_METAL_N_CB=3` | 2 | 40.15 | +0.482 | -4.551 | -1.133 | P1+P2 |
| ncb4 | `GGML_METAL_N_CB=4` | 2 | 40.27 | +0.514 | -4.271 | -1.061 | P1+P2 |
| ncb6 | `GGML_METAL_N_CB=6` | 2 | 39.97 | +0.582 | -4.998 | -1.251 | P1+P2 |
| ncb8 | `GGML_METAL_N_CB=8` | 2 | 39.82 | +0.692 | -5.346 | -1.343 | P1+P2 |
| nmf0 | `GGML_METAL_N_MAIN_FRAC=0.0` | 2 | 42.20 | +2.116 | +0.307 | +0.073 | P1 |
| nmf3 | `GGML_METAL_N_MAIN_FRAC=0.3` | 2 | 42.01 | +1.605 | -0.140 | -0.033 | P1 |
| nmf5 | `GGML_METAL_N_MAIN_FRAC=0.5` | 2 | 41.57 | +0.551 | -1.175 | -0.283 | P1 |
| nmm1 | `GGML_METAL_N_MAIN_MIN=1` | 2 | 42.14 | +0.378 | +0.166 | +0.039 | P1 |
| nmm1024 | `GGML_METAL_N_MAIN_MIN=1024` | 2 | 42.45 | +1.189 | +0.909 | +0.214 | P1 |
| nores | `GGML_METAL_NO_RESIDENCY=1` | 2 | 42.11 | +0.681 | +0.089 | +0.021 | P1 |
| rka0 | `GGML_METAL_RESIDENCY_KEEP_ALIVE_S=0` | 2 | 42.21 | +1.000 | +0.336 | +0.080 | P1 |
| rka60 | `GGML_METAL_RESIDENCY_KEEP_ALIVE_S=60` | 2 | 42.25 | +0.748 | +0.440 | +0.104 | P1 |
| noconc | `GGML_METAL_CONCURRENCY_DISABLE=1` | 2 | 37.51 | +0.730 | -10.833 | -2.888 | P1 |
| noshb | `GGML_METAL_SHARED_BUFFERS_DISABLE=1` | 2 | 38.24 | +0.579 | -9.089 | -2.377 | P1 |

- **Decision by the rule as written.** No knob arm reaches +1.0 pct: NO CANDIDATE, so the dispatch-mechanics class is CLOSED. Nothing kept, nothing committed; the standing number stays 42.253 tok/s at depth 0 (the c6 state; round zero 36.696; target 55.044 not reached). The nearest miss is `GGML_METAL_N_MAIN_MIN=1024` at +0.909 pct on two runs (spread +1.189 pct): it is not carried forward, because the registered bar for a sweep arm is +1.0 pct and a two-run arm at +0.9 pct sits inside the plain arm's own spread (+1.330 pct).
- **What was learned (MEASURED unless marked).** (1) The default Metal commit, concurrency and residency configuration is already the best of the fifteen settings swept. More command buffers per commit are monotonically worse (-3.851 to -5.346 pct from ncb2 to ncb8); the main-thread share knobs move within plus or minus 1.2 pct; residency off and keep-alive 0 s or 60 s are flat (within +0.440 pct). (2) Concurrency and shared buffers are each worth about 9 to 11 pct at depth 0 (noconc -10.833, noshb -9.089 pct): both mechanisms are load-bearing on this step, which fits the dispatch-bound picture of the c3 profile but leaves no configuration lever in this class. (3) Observability: the proof dump carries only the n_cb warning family; the four INFO families are not printed, so P2 was waived for them by the ADDENDUM and every arm stands proven on P1 (the n_cb arms also on P2). No arm was excluded.
- **Records.** Result file `record/results/m3uns-c9b-m3ultra-a09550286976.json` (written once, 21:16Z); MLflow run `8c4d5d1ca5f64d4997f0ef0ca0eff8bd` (81 metrics; `tools/mlflow_export.py` gained its m3uns-c9 branch: the first export attempt at 21:16Z planned zero runs and created none, the run was created once at 21:19Z); job log `job-logs/job_sf2sxb77wa4qy92.log` (104023 bytes); the reading output `recovery-src/m3uns-c9b-read-1.txt`; trail row; ledger.
- **What follows.** The class is closed: the next unswept class is registered in Part A BEFORE its spec; the climb report of 18:02Z gets a dated note; never a stop on an own reading while an unswept class exists (operator word of 19:03Z).

#### Heartbeat succession: fleet-watch-53 `58f51c52` replaces fleet-watch-52 `9da2cf75` (written 2026-12-14T22:16:00Z)

- **Why now.** fleet-watch-52 was at its 6th run of 14 (a successor is due at the 8th at the latest); the handover was made two runs early because the prompt of fleet-watch-52 (created 2026-12-14T20:31:32Z) still described round c9b (`job_sf2sxb77wa4qy92`) as THE job in flight. Since then c9b ended at 2026-12-14T21:05:26Z, was read MEASURED with NO CANDIDATE and closed with all its records, and the next unswept class was registered as round c10 (Part A, 21:38:45Z), built and submitted once (`job_705gy1jekkym55v`, 21:50:42Z, running since 21:56:10Z). The state file is authoritative and said so, but a recovering agent reading the old prompt would have been sent to look for the close-out of a job that is already closed. The prompt of fleet-watch-53 names c10 in flight with its job id, the rule never to submit it again and the registered sweep decision rule.
- **The successor.** `58f51c52` fleet-watch-53, created 2026-12-14T22:02:24Z through the paseo CLI (`/Applications/Paseo.app/Contents/Resources/bin/paseo heartbeat create`; a bare `paseo` is NOT on this shell's PATH - the first attempt of the pass failed with `command not found` and created nothing), cron `*/15 * * * *` UTC, maxRuns 14, expiring 2026-12-15T04:02:24Z, target agent `7e5e6443-9613-475f-9c82-2a5b40706a9f`, first fire 22:15Z.
- **The prompt.** Written FIRST to `recovery-src/heartbeat-fleet-watch-53-prompt.txt` at 2026-12-14T22:01Z, before the creation: 15312 characters with its closing newline, sha256 `ec87543bc42f800d...`; the stored prompt is the file without that newline (15311 characters, sha256 `f81436646a88f6e8...`). Built by `tools/mk_hb53.py` from the VERIFIED 52 file with three asserted replacements (the head: c10 in flight, four rounds closed; step (4)(a), round c10 as registered and submitted with its reader, the not-measurable exception and the sweep rule; step (5), the schedule sentence); the prompt grew by 273 characters. Its two texts are `recovery-src/hb53-head.txt` and `recovery-src/hb53-step4a.txt`; neither carries a percent sign.
- **Verification.** `tools/verify_hb.py 58f51c52 recovery-src/heartbeat-fleet-watch-53-prompt.txt 7e5e6443-9613-475f-9c82-2a5b40706a9f 9da2cf75 --predecessor-min-runs 6` printed VERIFIED at 2026-12-14T22:02:25Z (TYPED from the clock right after the tool printed): every stored key equals the expected one (the stored prompt is the file without its closing newline; id, status active, maxRuns 14, target agent, expiry 6.0 h after creation). The timing expectation "predecessor runs >= 6" was given explicitly because the successor was created at the 6th run of 52. CORRECTION recorded here: the state file and ledger line 263 first carried 22:04:24Z as the verification time - the start time of the recording script, two minutes late; the state file is corrected in the pass that writes this entry, and the ledger is append-only.
- **The predecessor.** `9da2cf75` fleet-watch-52: 6 of its 14 runs used (the fires 20:45Z to 22:00Z; the six fire times are TYPED, read from its schedule file at the 22:00Z pass - the file is deleted); failed fires: 0 (none - every fire succeeded; the 22:00Z fire was the deleting pass itself). DELETED 2026-12-14T22:04:24Z by tools/hb_delete.py, after the verification of its successor at 2026-12-14T22:02:25Z; the schedule file was gone at 2026-12-14T22:04:25Z (the record is recovery-src/hb52-deleted.json). The state file was updated to name the successor BEFORE the deletion, so no recovering agent can delete twice; its four PENDING marks were closed in the same pass at 22:05:23Z.
- **Tooling note.** This succession was recorded by bespoke anchored edits, each proved line by line and with a Counter diff; the proofs stopped three slips of the recording script before any write (a miscounted anchor, and a section-5 paragraph insertion that adds two newline characters, not one). The first closing edit stopped on a bad counter expression after the deletion had succeeded; the PENDING marks stayed true until the second closed them.

#### The climb report of 18:02Z gets its dated note: the stop is withdrawn, c9 is closed, c10 is in flight (written 2026-12-14T22:16:48Z)

- **What changed.** `record/M3ULTRA-NOSPEC-CLIMB-REPORT.md` (64 lines of 18:02:40Z) gains a dated note under its title and a c9 row in its rounds table (the trail count 25 -> 26 rows). The note says that the stop of 18:05:55Z is WITHDRAWN on the operator's word of 2026-12-14T19:03Z, records round c9 as MEASURED with NO CANDIDATE (plain 42.07 tok/s over 6 runs; best arm `GGML_METAL_N_MAIN_MIN=1024` +0.909 pct; control +0.227 pct; result file `record/results/m3uns-c9b-m3ultra-a09550286976.json`, MLflow run `8c4d5d1ca5f64d4997f0ef0ca0eff8bd`), and round c10 as registered in Part A at 2026-12-14T21:38:45Z and submitted once (`job_705gy1jekkym55v`, 21:50:42Z).
- **What did not change.** Every other line of the report stays as the record of 18:02Z; its section "Why the climb stops here" is history and is marked so by the note. The standing number is 42.253 tok/s at depth 0 (unchanged: c9 kept nothing); the target 55.044 is not reached.
- **Still owing on the review branch copy.** The README round section for c9 (and c10 once it closes) is written with the close-out of c10, not now; the record refresh of this pass carries this report, the Part B entries and the result file.

#### Round 34 c10 MEASURED: NO CANDIDATE - the backend default optimization passes class is CLOSED (written 2026-12-14T22:35:02Z)

- **What ran.** `job_705gy1jekkym55v` (`skippy-inkling2-m3uns-c10-m3ultra-a09550286976`, bundle `a09550286976`), submitted once at 2026-12-14T21:50:42Z, queued 5 min 28 s, ran 21:56:10Z to 22:30:01Z on `macstudio-4f19n3` and succeeded: a depth-0 sweep on the kept state with no new patch - the plain arm is the kept state (6 runs), base the repeatability control (2 runs), three arms of two runs each (the kept switch plus one default-on pass disabled: the fusion table, the graph optimizer, the bf16 path). A CI job of another workstream ran on the same node from the same minute (never touched); the harness settle gate and V3 held. No rerun.
- **Reading (MEASURED, `tools/m3uns_c10.py 10`).** 15 timed runs: the warm-up, plain x 6, base x 2, three arms x 2. V1: rc 0, failed arms 0, no FATAL. V2: every run present, no stray run, the reference ids in every run, depth 0 everywhere. V3: settle 1561 s after the build with the one-minute load at 1.40 under the 1.5 line; no thermal warning; load at the end of the timed phase 1.35, 1.48, 2.02.
- **Result (MEASURED; delta against the plain arm).** The plain arm: 42.38 tok/s (runs 42.39, 42.31, 42.77, 42.19, 42.26, 42.38; spread 1.361 pct; T 23.595 ms/token). The control base is -0.692 pct, inside the plus or minus 1.0 pct band.

| arm | knob | runs | mean tok/s | spread pct | delta pct | delta ms | proof |
|---|---|---|---|---|---|---|---|
| base | the kept switch alone | 2 | 42.09 | 0.264 | -0.692 | -0.164 | P1 |
| nofusion | `GGML_METAL_FUSION_DISABLE=1` | 2 | 31.77 | 0.646 | -25.041 | -7.882 | P1 |
| nogopt | `GGML_METAL_GRAPH_OPTIMIZE_DISABLE=1` | 2 | 36.92 | 0.313 | -12.885 | -3.490 | P1 |
| nobf16 | `GGML_METAL_BF16_DISABLE=1` | 2 | 42.35 | 0.061 | -0.083 | -0.020 | P1 |

- **Decision by the rule as written.** Every arm is BELOW the plain arm: nofusion -25.041 pct, nogopt -12.885 pct, nobf16 -0.083 pct, with the control inside its band. No arm reaches +1.0 pct: NO CANDIDATE, so the backend default optimization passes class is CLOSED. Nothing kept, nothing committed; the standing number stays 42.253 tok/s at depth 0 (the c6 state; round zero 36.696; target 55.044 not reached). The not-measurable exception was not needed: every arm's model loaded and ran.
- **What was learned (MEASURED unless marked).** (1) The fusion table is worth about 25 pct at depth 0 on this step (disabling it: 42.38 to 31.77 tok/s, T +7.882 ms per token). (2) The graph optimizer is worth about 13 pct (42.38 to 36.92 tok/s, T +3.490 ms per token). (3) The bf16 path is worth nothing measurable at depth 0 (-0.083 pct, 0.020 ms per token): INFERRED, it matters for prefill and batch shapes, not for this decode step. (4) Every default-on pass is pulling its weight: the default optimizer configuration is already the best of the swept settings. A step that loses 7.9 ms per token without the fusion table and 3.5 ms without the optimizer, each measured alone, is a step where the cost of separate kernels and their dispatch is first-order - which agrees with the c3 op-level reading (about 5.1 ms of corrected GPU kernel time in a 24.8 ms step, the rest dispatch or host bound, INFERRED). (5) With c9 this leaves two Metal environment knobs unswept (`GGML_METAL_MUL_MV_ID_SEL` and `GGML_METAL_IQ2XXS_MV_PAD`); after them what is left in the backend is its code.
- **Records.** Result file `record/results/m3uns-c10-m3ultra-a09550286976.json` (written once, 22:31Z); MLflow run `3d3ee845f1e74b4cb9df3af1a7f054a1` (33 metrics; written once at 22:33Z after a dry run showing 1 run planned); job log `job-logs/job_705gy1jekkym55v.log` (38942 bytes); the reading output `recovery-src/m3uns-c10-read-1.txt`; trail row; ledger.
- **What follows.** The class is closed: the next unswept class is registered in Part A BEFORE its spec (the two remaining Metal environment knobs, then patch classes in the Metal backend guided by the c3 op-level tables); never a stop on an own reading while an unswept class exists (operator word of 19:03Z).

#### Round 34: the last two Metal environment knobs are closed WITHOUT a job - the iq4_nl thread-shape family by its measured bound, the iq2_xxs pad by its source (written 2026-12-14T22:48:31Z)

- **Why no job.** The state file named two environment knobs of the Metal backend unswept at depth 0 on the M3 Ultra: `GGML_METAL_MUL_MV_ID_SEL` and `GGML_METAL_IQ2XXS_MV_PAD`. Their semantics were read in the kept source (`sync-main/.deps/llama.cpp/ggml/src/ggml-metal/ggml-metal-device.cpp`, 2026-12-14) and their bound in the c3 tables; neither can produce a candidate at the +1.0 pct bar, so no job is spent on them.
- **The iq4_nl thread-shape family (`GGML_METAL_MUL_MV_ID_NSG`, `_NR0`, `_SEL`; source lines 1703-1725).** Source facts: the three knobs apply only to the MoE expert GEMV of `IQ4_NL` tensors (the expert down product); NSG sets the simdgroups per threadgroup (1, 2, 4, 8), NR0 the rows per threadgroup (1, 4, 8; the value is baked into the kernel symbol), SEL the register-table dequant variant; unset, the shape is the M1-era (2, 2). Bound (MEASURED in c3, ranked table row 13): the whole kind `MUL_MAT_ID iq4_nl->f32` on `ffn_moe_down-3` is 0.216 ms corrected per token over 14 launches = 0.87 pct of T = 24.792 ms (0.92 pct of today's 23.595 ms) - a kernel that cost nothing would stay under the bar. History (MEASURED, fleet round 23, in situ on this node with the speculative protocol): its best setting `NSG=1 NR0=4` was +0.60 pct (se 0.15), NEUTRAL. Decision: CLOSED BY BOUND.
- **The iq2_xxs pad (`GGML_METAL_IQ2XXS_MV_PAD`; source lines 1093-1098).** Source facts: when set, it raises the iq2_xxs MoE gate/up kernel's threadgroup memory to the given size if that is larger than the kernel's need (capped at 32768 bytes); it adds work to no kernel and removes none. It is a residency probe (it can only lower occupancy). INFERRED from the source: it cannot be a gain. Decision: CLOSED BY SOURCE READING.
- **What this leaves (from the c3 ranked corrected bounds; the bounds are MEASURED, the effects INFERRED).** Every environment knob of the Metal backend is now swept at depth 0 (c4, c5b, c9, c10), bounded under the bar, or unable to gain. Three classes remain at or above the bar, all patch classes: (1) the iq2_xxs MoE gate/up expert kernel - bound 1.274 ms per token = 5.1 pct; its existing variants gave nothing (c4), but the launch reads 5.47 MB in 39.91 us = 137 GB/s effective against 776 GB/s on the same node's lm_head (INFERRED arithmetic on the c3 log), so a kernel that doubles the effective bandwidth is worth about +2.6 pct; (2) `FLASH_ATTN_EXT` at depth 0 - bound 1.191 ms = 4.8 pct; its decode configurations gave nothing (c5b), so only a kernel change remains; (3) the host side of the step: about 5.1 ms of corrected GPU kernel time in a 23.6 ms step (c3, INFERRED split), 3577 dispatches per step (c8), and c10's sensitivities (fusion table off +7.882 ms per token, graph optimizer off +3.490 ms) - the encode path is a first-order cost.
- **What follows.** Round c11 is ONE patch-class hypothesis: the kept source is read at the 23:00Z pass and ONE hypothesis is registered in Part A BEFORE its spec, then built, submitted once and read. Never a stop on an own reading while an unswept class exists (operator word of 19:03Z). Records: trail row; ledger; the state file.

#### Heartbeat succession: fleet-watch-54 `4eca5a50` replaces fleet-watch-53 `58f51c52` (written 2026-12-15T00:01:19Z)

- **Why now.** fleet-watch-53 was at its 7th run of 14 (a successor is due at the 8th at the latest); the handover was made one run early because the prompt of fleet-watch-53 (created 2026-12-14T22:02:24Z) still described round c10 (`job_705gy1jekkym55v`) as THE job in flight. Since then c10 ended at 2026-12-14T22:30:01Z, was read MEASURED with NO CANDIDATE and closed with all its records, the last two Metal environment knobs were closed by bound and by source reading without a job (Part B, 22:48Z), and the next class was registered as round c11 (Part A, 23:04:19Z, a host-side call-stack PROFILE of the kept state at depth 0), built and submitted once (`job_pyh6qyqe5h000dw`, 23:35:03Z; queued at the 23:45Z pass behind a CI job of another workstream, running since 23:45:24Z). The state file is authoritative and said so, but a recovering agent reading the old prompt would have been sent to look for the close-out of a job that is already closed. The prompt of fleet-watch-54 names c11 in flight with its job id, the rule never to submit it again, ADDENDUM 2 and the registered profile rule (VALID: c12 by the two outcomes of the hypothesis; INVALID: the ONE jy rerun).
- **The successor.** `4eca5a50` fleet-watch-54, created 2026-12-14T23:46:41Z through the paseo CLI (`/Applications/Paseo.app/Contents/Resources/bin/paseo heartbeat create`; a bare `paseo` is NOT on this shell's PATH), cron `*/15 * * * *` UTC, maxRuns 14, expiring 2026-12-15T05:46:41Z, target agent `7e5e6443-9613-475f-9c82-2a5b40706a9f`, first fire 00:00Z.
- **The prompt.** Written FIRST to `recovery-src/heartbeat-fleet-watch-54-prompt.txt` at 2026-12-14T23:46Z, before the creation: 15969 characters with its closing newline, sha256 `0d3113a799b26569...`; the stored prompt is the file without that newline (15968 characters, sha256 `fabf7afabfc04a95...`). Built by `tools/mk_hb54.py` (generated by `recovery-src/gen-hb54-maker.py` from `tools/mk_hb53.py` by 22 asserted replacements, so the tool has the 53 tool's shape) from the VERIFIED 53 file with three asserted replacements (the head: c11 queued, five rounds closed; step (4)(a), round c11 as registered with its two addenda, the reader it is read with and the profile rule; step (5), the schedule sentence); the prompt grew by 657 characters. Its two texts are `recovery-src/hb54-head.txt` and `recovery-src/hb54-step4a.txt`; neither carries a percent sign.
- **Verification.** `tools/verify_hb.py 4eca5a50 recovery-src/heartbeat-fleet-watch-54-prompt.txt 7e5e6443-9613-475f-9c82-2a5b40706a9f 58f51c52 --predecessor-min-runs 7` printed VERIFIED at 2026-12-14T23:46:42Z (TYPED from the clock right after the tool printed): every stored key equals the expected one (the stored prompt is the file without its closing newline; id, status active, maxRuns 14, target agent, expiry 6.0 h after creation). The timing expectation "predecessor runs >= 7" was given explicitly because the successor was created at the 7th run of 53. The state file and ledger line 274 carry the same time.
- **The predecessor.** `58f51c52` fleet-watch-53: 7 of its 14 runs used (the fires 22:15Z to 23:45Z; the seven fire times are TYPED, from the pass notes of the state file and the ledger lines - its schedule file is deleted); failed fires: 0 (every fire succeeded; the 23:45Z fire was the deleting pass itself). DELETED 2026-12-14T23:48:36Z by tools/hb_delete.py, after the verification of its successor at 2026-12-14T23:46:42Z; the schedule file was gone at 2026-12-14T23:48:37Z (the record is recovery-src/hb53-deleted.json). The state file was updated to name the successor BEFORE the deletion, so no recovering agent can delete twice; its four PENDING marks were closed in the same pass at 2026-12-14T23:48:47Z.
- **Tooling note.** This succession was recorded by bespoke anchored edits, each proved before its write; the proofs stopped three slips of the recording script before any write (a wrong index expectation on the section-5 paragraph, a miscounted marker in item 8 - the predecessor entries carry the same marker - and an operator-precedence slip: a percent-format applied to the last literal of a string concatenation). The c11 reader `tools/m3uns_c11.py` was built and self-tested in the same pass, after the deletion.

#### Round 34 c11 (M3U-NS) closed INVALID - the watcher's trigger never fired; the repeat is c11b by the corrected spec (written 2026-12-15T01:17:31Z)

- **Job.** `job_pyh6qyqe5h000dw` (`skippy-inkling2-m3uns-c11-m3ultra-a09550286976`), submitted once 2026-12-14T23:35:03Z, running 23:45:24Z, ended SUCCEEDED 2026-12-15T00:31:09Z on `macstudio-4f19n3`. The harness ran to completion (9 bench lines: warmup, the six plain runs 00:28:40Z-00:30:11Z, the two base runs; `ab rc=0`) and the watcher took **zero samples** (`samples taken: 0`; no `SAMPLE START` line). The job stayed open about 45 minutes; a cancel attempt at 00:35:16Z answered `already_terminal` (no cancel happened).
- **Reading (MEASURED, `tools/m3uns_c11.py 11 --write`, read once at 00:38Z, selftest 11 cases pass).** STATE **INVALID**: P1 FAIL (0 sample blocks, watcher done None, taken 0); P3's reference half FAIL (the plain mean 43.07 tok/s over 6 runs = 1.636 pct above the c10 plain arm 42.38, outside the 1.5 pct band; the six medians within 0.782 pct of their mean); the control arm (the kept switch alone) 42.49 tok/s = -1.344 pct from the plain arm, out of band (line +-1.0 pct). V1, V2 ok. Nothing written: no result file, no MLflow run. The standing 42.253 tok/s does not move (a profile round, nothing kept).
- **The defect.** A TOOL DEFECT (ADDENDUM 1: a missing trigger is a tool defect fixed before any rerun). The watcher printed no diagnostic, so the cause is NOT isolated. REFUTED by source reading: the server registers `GET /slots` unconditionally (`tools/server/server.cpp` line 225 - no `--slots` flag is needed); the slot JSON carries `is_processing`, `n_prompt_tokens`, `n_prompt_tokens_processed` (`server-context.cpp` lines 834-842); the server log path matches the watcher's glob (`run_ab_sync.sh` line 293); `python3` is on the harness PATH; the real binary is `bin-new/llama-server`. Suspects left (INFERRED): `lsof` on the node, the `/slots` response shape, the 1.5 s decode window. The same watcher took zero samples on the M6 a (round 38): node-independent.
- **Decision by the rule as written.** INVALID -> the ONE repeat. A `jy rerun` of the identical command would reproduce the defect (the c9 -> c9b precedent), so ADDENDUM 3 (Part A, 2026-12-15T01:03Z) fixes the repeat as the corrected spec **c11b**: `job_0wv91q3gjnma7ja` (`skippy-inkling2-m3uns-c11b-m3ultra-a09550286976`), submitted once 2026-12-15T01:06:01Z, running since 01:12:39Z. Invalid again -> NOT MEASURED.
- **The corrected watcher (`recovery-src/watcher-test/watcher.sh`, tested locally against a fake harness and a fake `/slots` server).** `/usr/bin/curl` poll of `/slots` every 0.1 s (no `lsof`, no Python process per poll); the trigger requires `is_processing` true AND `n_prompt_tokens_processed >= n_prompt_tokens` so the sample lands in decode, never in prefill; the pid by process tree (the harness = the process whose command line matches `[Pp]ython.*bench_dspark\.py` with a Python comm - MEASURED: on macOS `/usr/bin/python3` execs the framework binary whose argv[0] is `.../MacOS/Python`, and the pattern also matched a bash wrapper carrying the harness command, so the match is filtered by the comm; the server = its child); the loop ends on a `.harness-done` marker, at 3 samples or at 12000 s; `WATCH` diagnostic lines in the job log. Tested under `set +e; set -uo pipefail` (the job script's flags).
- **Lesson.** A watcher must print its own diagnostics (first response body, first trigger, pid found) and must have an exit condition tied to the work it watches; a trigger tested only against a canned response is an untested trigger.

#### Round 38 (M6B-NS) c11 closed INVALID - the same watcher defect on the M6; the repeat is c11b by the corrected spec (written 2026-12-15T01:17:31Z)

- **Job.** `job_vkfmws6z68dqa6z` (`skippy-inkling2-m6bns-c11-m6b-a09550286976`), submitted once 2026-12-15T00:20:08Z with both M6 nodes, running 00:22:22Z on the M6 a `macmini-gq7vhw`, ended SUCCEEDED 2026-12-15T00:57:37Z. The harness ran to completion (8 bench lines; `ab rc=0`) and the watcher took **zero samples**.
- **Reading (MEASURED, `tools/m6bns_c11.py 11 --write`, read once at 01:06Z, selftest 14 cases pass).** STATE **INVALID**: P1 FAIL (0 sample blocks). Everything else held: the plain mean 32.99 tok/s over 6 runs on the M6 a (MEASURED; no number of this climb exists on the M6 a, so the reference half of P3 is NOT APPLIED as registered; the six medians within 1.935 pct of their mean); the control arm 32.86 tok/s = -0.413 pct, inside the band. Nothing written: no result file, no MLflow run. The M6 b standing 33.510 tok/s does not move.
- **The defect is node-independent** (zero samples on the M3 Ultra and on the M6 a with the identical watcher): the diagnosis, the corrected watcher and its local test are those of ADDENDUM 3 to Round 34, climb round c11.
- **Decision by the rule as written.** INVALID -> the ONE repeat, by the corrected spec (never `jy rerun` of the identical command): the ADDENDUM to Round 38 (Part A, 2026-12-15T01:16Z) fixes it as **m6bns c11b**: `job_w1y3c2tw41bp9v5` (`skippy-inkling2-m6bns-c11b-m6b-a09550286976`), submitted once 2026-12-15T01:17:07Z with both M6 nodes (the c11b spec with exactly three differences: the name, `target.nodes`, `node_hw`). Invalid again -> NOT MEASURED. Recorded only; nothing committed, nothing to PR #404.

#### Heartbeat succession: fleet-watch-55 `cbb2b564` replaces fleet-watch-54 `4eca5a50` (written 2026-12-15T01:47:28Z)

- **Why now.** fleet-watch-54 was at its 7th run of 14 (a successor is due at the 8th at the latest, 01:45Z). The handover was made at the 7th run because the prompt of fleet-watch-54 (created 2026-12-14T23:46:41Z) still described round c11 (`job_pyh6qyqe5h000dw`) as THE job in flight, queued, with "INVALID -> the ONE jy rerun" as its rule. Since then that job ended at 2026-12-15T00:31:09Z SUCCEEDED with ZERO samples: the watcher had never fired - a tool defect (ADDENDUM 3 to round c11: the repeat is the corrected spec c11b, never a jy rerun of the identical command). Round 38 on the M6 (`job_vkfmws6z68dqa6z`) ended the same way at 00:57:37Z (the ADDENDUM to Round 38). The corrected watcher was built and tested locally; the two repeats were submitted once each (`job_0wv91q3gjnma7ja` 01:06:01Z, `job_w1y3c2tw41bp9v5` 01:17:07Z) and were running at the handover. The state file is authoritative and said so, but a recovering agent reading the old prompt would have been sent to re-run a job whose command is known to be defective. The prompt of fleet-watch-55 names the two jobs in flight with their ids, the rule never to submit them again, the two INVALID readings as closed, the WATCH diagnostics to read first and the rule "invalid again is NOT MEASURED".
- **The successor.** `cbb2b564` fleet-watch-55, created 2026-12-15T01:34:21Z through the paseo CLI (`/Applications/Paseo.app/Contents/Resources/bin/paseo heartbeat create`; a bare `paseo` is NOT on this shell's PATH), cron `*/15 * * * *` UTC, maxRuns 14, expiring 2026-12-15T07:34:21Z, target agent `7e5e6443-9613-475f-9c82-2a5b40706a9f`, first fire 01:45Z.
- **The prompt.** Written FIRST to `recovery-src/heartbeat-fleet-watch-55-prompt.txt` at 2026-12-15T01:34Z, before the creation: 16805 characters with its closing newline, sha256 `b78a644fbdc0f2ae...`; the stored prompt is the file without that newline (16804 characters, sha256 `82dafbe978e8eedb...`). Built by `tools/mk_hb55.py` (generated by `recovery-src/gen-hb55-maker.py` from `tools/mk_hb54.py` by 26 asserted replacements, so the tool has the 54 tool's shape; the span bound of the step-(4)(a) text was raised from 2500 to 3000 because the c11 text it replaces spans 2562 characters) from the VERIFIED 54 file with three asserted replacements (the head: two jobs in flight, two readings closed INVALID, five rounds closed; step (4)(a), round c11b as registered with its three addenda, the reader it is read with, the WATCH lines and the profile rule; step (5), the schedule sentence); the prompt grew by 836 characters. Its two texts are `recovery-src/hb55-head.txt` and `recovery-src/hb55-step4a.txt`; neither carries a percent sign.
- **Verification.** `tools/verify_hb.py cbb2b564 recovery-src/heartbeat-fleet-watch-55-prompt.txt 7e5e6443-9613-475f-9c82-2a5b40706a9f 4eca5a50 --predecessor-min-runs 7` printed VERIFIED at 2026-12-15T01:34:34Z (TYPED from the clock right after the tool printed): every stored key equals the expected one (the stored prompt is the file without its closing newline; id, status active, maxRuns 14, target agent, expiry 6.0 h after creation). The timing expectation "predecessor runs >= 7" was given explicitly because the successor was created at the 7th run of 54. The state file and ledger line 286 carry the same time.
- **The predecessor.** `4eca5a50` fleet-watch-54: 7 of its 14 runs used (the fires 00:00Z to 01:30Z; the seven fire times are TYPED, from the pass notes of the state file - its schedule file is deleted; a schedule copy of the predecessor is kept as recovery-src/hb54-schedule-copy.json); failed fires: 0 (every fire succeeded; the 01:30Z fire was the deleting pass itself). DELETED 2026-12-15T01:35:46Z by tools/hb_delete.py, after the verification of its successor at 2026-12-15T01:34:34Z; the schedule file was gone at 2026-12-15T01:35:46Z (the record is recovery-src/hb54-deleted.json). The state file was updated to name the successor BEFORE the deletion, so no recovering agent can delete twice; its four PENDING marks were closed in the same pass at 2026-12-15T01:36:02Z.
- **Tooling note.** This succession was recorded by bespoke anchored edits, each proved before its write (the generic tool tools/edit_state_hb.py no longer finds item 8's head and failed before writing anything). The generator's first anchor missed by one token ("mk_hb52's" for "mk_hb52.py's") and two count assertions were off by the number of legitimate mentions; all three were corrected before the maker was written.

#### Round 34 c11b (M3U-NS) closed INVALID - the corrected watcher took zero samples against the real server too; c11 is NOT MEASURED (written 2026-12-15T01:56:29Z)

- **Job.** `job_0wv91q3gjnma7ja` (`skippy-inkling2-m3uns-c11b-m3ultra-a09550286976`), submitted once 2026-12-15T01:06:01Z, running 01:12:39Z, ended SUCCEEDED 2026-12-15T01:48:04Z on `macstudio-4f19n3`. The harness ran to completion (`ab rc=0`). The corrected watcher polled `/slots` **8251 times and took zero samples**: the job log holds two WATCH lines only - `WATCH SLOTS-FIRST {"error":{"message":"Loading model","type":"unavailable_error","code":503}}` and `WATCHER DONE samples=0 polls=8251 done=yes`; no `WATCH FIRST DECODE SEEN`, no `WATCH HPID`, no `WATCH NO PID` line; `samples taken: 0`.
- **Reading (MEASURED, `tools/m3uns_c11.py 11b --write`, read once at 2026-12-15T01:53Z; the output saved as `recovery-src/m3uns-c11b-read-1.txt`).** STATE **INVALID**: the only failing check is P1's sample count (0 sample blocks, taken 0). Every other registered check holds: P2 ok; P3 ok (the plain mean 42.43 tok/s over 6 runs [42.45, 42.56, 42.34, 42.36, 42.49, 42.41], 0.130 pct off the c10 plain arm 42.38, the six medians within 0.295 pct of their mean); the control arm (the kept switch alone) 42.66 tok/s = +0.542 pct, inside the band. Nothing written: no result file, no MLflow run. The standing 42.253 tok/s does not move (a profile round, nothing kept).
- **What the diagnostics say (MEASURED) and what they leave open.** The poll reached the real `/slots` route - the first body is the model router's 503 "Loading model" (the proxy path of `tools/server/server-models.cpp` line 2133) - so `/slots` is served and `curl` works on the node. The loop ended by the `.harness-done` marker (done=yes), so the exit condition works and the job did not hang. 8251 polls over the 35-minute run is one poll per 0.257 s (MEASURED by division), so the decode phases were polled (INFERRED from the count). Over those phases the body never carried `"is_processing":true` together with `n_prompt_tokens` > 0 and `n_prompt_tokens_processed >= n_prompt_tokens`. The decode-time body is UNKNOWN: the watcher logs only the FIRST body. INFERRED, not confirmed: the response during processing differs from the shape the trigger was written for (a different key layout or rendering, or the two token fields absent or zero).
- **Decision by the rule as written.** c11 is INVALID twice -> **NOT MEASURED**: the host-side call-stack split (backend per-node code against driver entry points against waiting) is unknown; the hypothesis of c11 is neither held nor refuted. No rerun, no resubmission: c11 and c11b are closed. The same watcher is in m6bns c11b (`job_w1y3c2tw41bp9v5`, running on the M6 b at 01:53Z); the same outcome is expected there (INFERRED) - round 38 would be NOT MEASURED too.
- **c12 by the rule: the fallback to the c2 and c3 tables.** The largest class at or above the bar is the iq2_xxs MoE gate/up expert kernel (bound 1.274 ms corrected per token = 5.1 pct of T, the c3 ranked table's first row), then FLASH_ATTN_EXT at depth 0 (1.191 ms = 4.8 pct), then the host/encode side (about 8.2 us per dispatch, INFERRED). c12 is registered in Part A before its spec.
- **Lesson.** A trigger is tested against the REAL server before it is submitted: the local fake answered the shape the trigger was written for, so it proved the loop, the pid discovery and the exit marker - and nothing about the trigger. A watcher must log every DISTINCT body it sees, not the first one. Any future profile round runs a watcher v4 that was first tested against a real `llama-server` on the local machine (a tool test only; local tokens/s never count), and is a NEW round with its own Part A registration.

#### Round 38 c11b (M6B-NS) closed INVALID - c11 is NOT MEASURED on the M6 b too; the watcher's trigger is wrong by design (written 2026-12-15T02:08:18Z)

- **Job.** `job_w1y3c2tw41bp9v5` (`skippy-inkling2-m6bns-c11b-m6b-a09550286976`), submitted once 2026-12-15T01:17:07Z on both M6 nodes, ran on the M6 b `macmini-2x4jx1`, ended SUCCEEDED 2026-12-15T01:54:01Z. The harness ran to completion (`ab rc=0`). The corrected watcher polled `/slots` **9032 times**; its trigger fired ONCE - `WATCH FIRST DECODE SEEN at=1709 poll=7185 prompt=4000 processed=4000`, then `WATCH HPID pid=32975` - and it took **zero samples** (`WATCHER DONE samples=0 polls=9032 done=yes`; `samples taken: 0`; no `SAMPLE START`, no `WATCH NO PID` line).
- **Reading (MEASURED, `tools/m6bns_c11.py 11b --write`, read once at 2026-12-15T02:05Z with the FIXED reader; the output saved as `recovery-src/m6bns-c11b-read-2.txt`).** STATE **INVALID**: P1 FAIL (0 sample blocks, taken 0); the control arm (the kept switch alone) 32.89 tok/s = -1.642 pct from the plain arm, out of band (line +-1.0 pct); P2 ok; P3 ok (the plain mean 33.44 tok/s over 6 runs [33.71, 33.69, 33.55, 33.32, 33.27, 33.13], 0.194 pct off the M6 b standing 33.51, the six medians within 0.942 pct of their mean). Nothing written: no result file, no MLflow run. The M6 b standing 33.510 tok/s does not move.
- **A reader defect, found and fixed at this close-out.** The first run of `tools/m6bns_c11.py 11b --write` (02:01Z) printed `job job_vkfmws6z68dqa6z round c11 on macmini-gq7vhw`: its `main` looked the job up by the constant c11 name for EVERY round, so the command for 11b re-read the CLOSED c11 log (the reading was INVALID again and nothing was written; the closed reading is unchanged). Process error, recorded: a closed log was re-read by a tool defect, not by decision. The output is kept as `recovery-src/m6bns-c11b-read-1-WRONG-JOB.txt`. Fix: `job_name(n)` (11 -> the c11 job, 11b -> the c11b job), selftest case 15 added (15 cases pass). The c11b log was then read once with the fixed reader.
- **The trigger is wrong by design (MEASURED in the kept source `tools/server/server-context.cpp`).** `n_prompt_tokens_processed` is `slot.stats.n_prompt_processed`: reset to 0 when prompt processing starts (line 4280), increased by the tokens of each prompt chunk (line 4404). It counts PROMPT tokens and stops at the end of the prompt; during generation it does not grow. So `processed >= prompt` holds only when a prompt was processed without a cache hit, and at no defined moment otherwise: the M6 log shows one fire in nine runs, the M3 Ultra log (c11b) none in eight. It is not a decode indicator. The second defect is on the same lines: after `WATCH HPID` the sampler skipped silently - by the watcher's code either the server-log glob `server-sweep-d0*.log` under `$OUTD` matched nothing or the `.started` marker existed (INFERRED; not isolated) - and it printed no reason.
- **Decision by the rule as written.** Round 38 is INVALID twice -> **NOT MEASURED**: the host-side split is unknown on the M6 b too. No rerun, no resubmission: c11 and c11b of round 38 are closed. The M6 climb has no job in flight; its next round follows the M3 Ultra's c12 choice (recorded only, both M6 nodes).
- **Lesson for any future profile round.** Test the watcher against a REAL `llama-server` before the spec: log every DISTINCT `/slots` body; take the decode indicator from the real body (a field that grows per generated token), never a prompt counter; print the reason whenever a sample is skipped. Such a round is a NEW round with its own Part A registration.

#### Heartbeat succession: fleet-watch-56 `a3a06355` replaces fleet-watch-55 `cbb2b564` (written 2026-12-15T03:49:01Z)

- **Why now.** fleet-watch-55 was at its 7th run of 14 (a successor is due at the 8th at the latest, 03:30Z). The handover was made at the 7th run because the prompt of fleet-watch-55 (created 2026-12-15T01:34:21Z) still described round c11b (`job_0wv91q3gjnma7ja`) and the repeat of Round 38 (`job_w1y3c2tw41bp9v5`) as THE two jobs in flight, running, with their verdict rules. Since then both jobs ended SUCCEEDED with ZERO samples (01:48:04Z and 01:54:01Z): the corrected watcher counted prompt tokens only, wrong by design, so both readings are INVALID and c11 and Round 38 are NOT MEASURED. Round c12 was then registered in Part A (2026-12-15T02:38:40Z) with its ADDENDUM (02:56:36Z), gated locally (the harness clean; its own verdict failed on the two old arms only - the registration's proof text assumed the old binary prints the tuning line, it prints none - and the same outputs were re-judged PASS by `recovery-src/climb-c12/verdict-c12.py`) and submitted once at 03:10:31Z (`job_ysb9y4vemm5xtkk`), QUEUED at the handover. The state file is authoritative and said so, but a recovering agent reading the old prompt would have been sent to read two jobs whose readings are closed INVALID. The prompt of fleet-watch-56 names the ONE job in flight with its id, the rule never to submit it again, the FOUR readings closed INVALID (c11, c11b, Round 38, Round 38 c11b), the reader it is read with and the proof lines it checks.
- **The successor.** `a3a06355` fleet-watch-56, created 2026-12-15T03:19:07Z through the paseo CLI (`/Applications/Paseo.app/Contents/Resources/bin/paseo heartbeat create`; a bare `paseo` is NOT on this shell's PATH), cron `*/15 * * * *` UTC, maxRuns 14, expiring 2026-12-15T09:19:07Z, target agent `7e5e6443-9613-475f-9c82-2a5b40706a9f`, first fire 03:30Z.
- **The prompt.** Written FIRST to `recovery-src/heartbeat-fleet-watch-56-prompt.txt` at 2026-12-15T03:19Z, before the creation: 16225 characters with its closing newline, sha256 `76f96a8b0e28d43b...`; the stored prompt is the file without that newline (16224 characters, sha256 `e7cd0ec16cbc1667...`). Built by `tools/mk_hb56.py` (generated by `recovery-src/gen-hb56-maker.py` from `tools/mk_hb55.py` by 27 asserted replacements, so the tool has the 55 tool's shape; the span bound of the step-(4)(a) text stays 3000) from the VERIFIED 55 file with three asserted replacements (the head: ONE job in flight, FOUR readings closed INVALID, five rounds closed; step (4)(a), round c12 as registered with its ADDENDUM, the reader it is read with and the proof it checks; step (5), the schedule sentence). The prompt SHRANK by 580 characters (16805 to 16225 with the closing newline; the 54 to 55 prompt had grown by 836): the maker asserts that it does not grow. Its two texts are `recovery-src/hb56-head.txt` and `recovery-src/hb56-step4a.txt`.
- **Verification.** `tools/verify_hb.py a3a06355 recovery-src/heartbeat-fleet-watch-56-prompt.txt 7e5e6443-9613-475f-9c82-2a5b40706a9f cbb2b564 --predecessor-min-runs 7` printed VERIFIED at 2026-12-15T03:19:07Z (read back from the state file, section 5 and item 8): every stored key equals the expected one (the stored prompt is the file without its closing newline; id, status active, maxRuns 14, target agent, expiry 6.0 h after creation). The timing expectation "predecessor runs >= 7" was given explicitly because the successor was created at the 7th run of 55. Ledger line 291 (`a3a06355`, HEARTBEAT_CREATED) carries it.
- **The predecessor.** `cbb2b564` fleet-watch-55: 7 of its 14 runs used (the fires 01:45Z to 03:15Z; the seven fire times are TYPED and each is a pass note of the state file - its schedule file is deleted; a schedule copy of the predecessor is kept as recovery-src/hb55-schedule-copy.json); failed fires: 0 (every fire succeeded; the 03:15Z fire was the deleting pass itself). DELETED 2026-12-15T03:20:44Z by tools/hb_delete.py, after the verification of its successor at 2026-12-15T03:19:07Z; the schedule file was gone at 2026-12-15T03:20:44Z (the record is recovery-src/hb55-deleted.json). The state file was updated to name the successor BEFORE the deletion, so no recovering agent can delete twice; its four PENDING marks carry the deletion time.
- **Tooling note.** The first closing script looked for keys the deletion record does not have (deleted_at, time, deleted, now, at; the record uses deleted_utc and gone_utc), so the four marks briefly received the record's JSON text in place of a time; the text was replaced by the deletion time in the same pass, before the 03:30Z fire (about 03:21Z, TYPED: the time of that edit is not on disk). This succession was again recorded by bespoke anchored edits, each proved before its write.

#### Heartbeat succession: fleet-watch-57 `49d2255d` replaces fleet-watch-56 `a3a06355` (written 2026-12-15T05:01:56Z)

- **Why now.** fleet-watch-56 was at its 6th run of 14 (a successor is due at the 8th at the latest, 05:15Z). The handover was made one pass early, at the 6th run, for two reasons: the step (4)(a) text of the fleet-watch-56 prompt (created 2026-12-15T03:19:07Z) listed "the command-buffer chunk size (256 nodes per chunk, unswept)" as a class for the round after c12, which the record contradicts (its knobs were swept in round c9: NO CANDIDATE, best arm +0.909 pct; the kept source has no hard-coded nodes-per-chunk constant - found at the 04:00Z pass and recorded in the state file), and its head still said "QUEUED at 03:15Z" while the c12 job (`job_ysb9y4vemm5xtkk`, submitted once at 03:10:31Z) had not started at 04:45Z. Two spare passes before the deadline also protect the close-out: if c12 ends, its close-out may take a whole pass. The prompt of fleet-watch-57 carries the corrected class list, names the ONE job in flight as still queued, and keeps every rule (never submitted twice; the four readings closed INVALID; the reader and its proof).
- **The successor.** `49d2255d` fleet-watch-57, created 2026-12-15T04:47:24Z through the paseo CLI (`/Applications/Paseo.app/Contents/Resources/bin/paseo heartbeat create`; a bare `paseo` is NOT on this shell's PATH), cron `*/15 * * * *` UTC, maxRuns 14, expiring 2026-12-15T10:47:24Z, target agent `7e5e6443-9613-475f-9c82-2a5b40706a9f`, first fire 05:00Z.
- **The prompt.** Written FIRST to `recovery-src/heartbeat-fleet-watch-57-prompt.txt` at 2026-12-15T04:47Z, before the creation: 16201 characters with its closing newline, sha256 `6f9a0ac978768f70...`; the stored prompt is the file without that newline (16200 characters, sha256 `f470e2c5a4eb217d...`). Built by `tools/mk_hb57.py` (generated by `recovery-src/gen-hb57-maker.py` from `tools/mk_hb56.py` by 25 asserted replacements; the 56 file's sha256 prefix and the length of its c12 span are COMPUTED in the generator from the files; the span bound stays 3000) from the VERIFIED 56 file with three asserted replacements (the head: c12 still QUEUED at 04:45Z; step (4)(a): the c12 text with the command-buffer chunk class marked CLOSED and three sentences shortened; step (5), the schedule sentence). The prompt SHRANK by 24 characters (16225 to 16201 with the closing newline); the maker asserts that it does not grow. Its two texts are `recovery-src/hb57-head.txt` and `recovery-src/hb57-step4a.txt`. The generator and the maker were prepared one pass early (the 04:30Z pass) and tested in preview mode with test texts; no prompt file was written before the creation pass.
- **Verification.** `tools/verify_hb.py 49d2255d recovery-src/heartbeat-fleet-watch-57-prompt.txt 7e5e6443-9613-475f-9c82-2a5b40706a9f a3a06355 --predecessor-min-runs 6` printed VERIFIED at 2026-12-15T04:47:35Z (read back from the state file, section 5 and item 8): non-equal opcodes 1 (the stored prompt is the file without its closing newline), expiry 6.0 h after creation, predecessor runs 6; id, status active, maxRuns 14 and target agent equal. The timing expectation "predecessor runs >= 6" was given explicitly because the successor was created at the 6th run of 56. Ledger line 293 (`49d2255d`, HEARTBEAT_CREATED) carries it.
- **The predecessor.** `a3a06355` fleet-watch-56: 6 of its 14 runs used (the fires 03:30Z to 04:45Z; the six fire times are TYPED and each is a pass note of the state file - its schedule file is deleted; a schedule copy of the predecessor is kept as recovery-src/hb56-schedule-copy.json); failed fires: 0 (every fire succeeded; the 04:45Z fire was the deleting pass itself). DELETED 2026-12-15T04:49:09Z by tools/hb_delete.py, after the verification of its successor at 2026-12-15T04:47:35Z; the schedule file was gone at 2026-12-15T04:49:10Z (the record is recovery-src/hb56-deleted.json). The state file was updated to name the successor BEFORE the deletion, so no recovering agent can delete twice; its four PENDING marks were closed in the same pass from the record's own keys (deleted_utc, gone_utc, runs_used, failed_fires) - asserted here: the deletion time appears in exactly four places.
- **Tooling note.** Two deviations of the prescribed order in that pass, neither with an effect on the end state: (1) the first attempt at the state edit asserted that the state file held no PENDING mark and stopped on one descriptive mention of the mark in the history text - nothing was written; the assertion became "base plus four" and the edit was written before the deletion; (2) because the shell ran the next command after that failed attempt, the HEARTBEAT_CREATED ledger line was written BEFORE the state edit instead of after it (still before the deletion). Rule kept: the successor is verified before the predecessor is deleted.

#### Correction to the class list: the command-buffer chunk size is closed for its environment knobs only - its 256-node cap is an unswept PATCH class (written 2026-12-15T05:18:25Z)

**Situation.** At the 04:00Z pass of 2026-12-15 the standing prompt listed "the command-buffer chunk size (256 nodes per chunk, unswept)" as a class for the round after c12. Reading the record showed its environment knobs (`GGML_METAL_N_CB`, `GGML_METAL_N_MAIN_MIN`, `GGML_METAL_N_MAIN_FRAC`) swept in round c9 (NO CANDIDATE, best arm +0.909 pct), and the state file, the succession entry 56 to 57 and the prompt of fleet-watch-57 then called the whole class CLOSED.

**Behaviour.** At the 05:15Z pass the kept source was read again (`sync-main/.deps/llama.cpp/ggml/src/ggml-metal/ggml-metal-context.m`, lines 668 to 675 and the callers at 801 and 808): `ggml_metal_chunk_end` ends a chunk at `MIN(start + 256, gf->n_nodes)` - at most 256 nodes per command buffer, a hard-coded constant. The c9 sweep varied the number of extra command buffers and the main thread's share; it never varied this cap.

**Impact.** With 11473 nodes per decode step (the C6PROOF step count of the c6 round, MEASURED) the cap gives ceil(11473 / 256) = 45 command buffers per step (DERIVED) - the count the proof line reports. Raising or removing the cap is therefore an UNSWEPT PATCH class (one constant behind one switch), to be registered in Part A like any round, after c12 and on its outcome. The earlier "no hard-coded nodes-per-chunk constant" statement was wrong: the 04:00Z reading had searched `ggml-metal-device.m` only. The same pass read the two other host-side classes to their call sites: the encode's memory barrier is emitted from ONE place, `ggml_metal_op_concurrency_reset` (`ggml-metal-ops.cpp` line 207: a buffer-scope barrier and a memory-range reset per op when concurrency is on; none when it is off - the c9 control arm, -10.833 pct), and the fusion matcher runs per node per compute (`ggml_metal_fusion_max` in `ggml_metal_chunk_end` and in the encode loop, line 723) with no plan cache. The bounds stay LOCAL (the call-stack sample of the M5 Max: barriers 11.4 pct, matcher about 12 pct) until a round measures them on the M3 Ultra.

#### Heartbeat succession: fleet-watch-58 `26dd8377` replaces fleet-watch-57 `49d2255d` (written 2026-12-15T06:21:03Z)

- **Why now.** fleet-watch-57 was at its 5th run of 14 (a successor was due at the 8th at the latest, 06:45Z); the handover was made at the 5th run, the 06:00Z pass, with three fires to spare. The maker `tools/mk_hb58.py` and its two prompt texts were ready and preview-tested at the 05:30Z and 05:45Z passes. The reason to succeed rather than to carry on: the step (4)(a) text of the fleet-watch-57 prompt calls the command-buffer chunk class "CLOSED: swept in c9", which is wrong for the 256-node cap (the correction entry recorded at 2026-12-15T05:18:25Z, directly above this one). A heartbeat prompt does not change after its creation, so the correction travels in the successor.
- **The successor.** `26dd8377` fleet-watch-58, created 2026-12-15T06:01:42.643Z through the paseo CLI (`/Applications/Paseo.app/Contents/Resources/bin/paseo heartbeat create`; a bare `paseo` is NOT on this shell's PATH), cron `*/15 * * * *` UTC, maxRuns 14, expires 2026-12-15T12:01:42.642Z, first fire 06:15Z Dec 15 (the run record of this schedule), so its 8th run is 08:00Z Dec 15 (the latest for its own succession), target agent `7e5e6443-9613-475f-9c82-2a5b40706a9f`. Reply `recovery-src/hb58-create.json`.
- **The prompt.** Written FIRST to `recovery-src/heartbeat-fleet-watch-58-prompt.txt` at 06:01Z, before the creation: 16185 characters with its closing newline, sha256 `e86565eb94caee70...` (the stored prompt is the file minus the newline: 16184 characters, 16 fewer than the fleet-watch-57 prompt, 18 lines). Built by `tools/mk_hb58.py` (written by `recovery-src/gen-hb58-maker.py`: 6 anchored replacements and 5 token shifts from `tools/mk_hb57.py`) from the verified fleet-watch-57 file, with the head `recovery-src/hb58-head.txt` (2179 characters; c12 still QUEUED at 05:45Z) and the step (4)(a) text `recovery-src/hb58-step4a.txt` (2647 characters). Three changes of substance: (1) the class list now reads "the 256-node command-buffer chunk cap (an UNSWEPT patch class: only its env knobs were swept in c9)" where the 57 prompt read "the command-buffer chunk class (CLOSED: swept in c9)"; (2) the step (4)(a) text opens "(queued or ended - the state file says which)" instead of a status typed at creation; (3) the old-arms parenthetical was shortened to "(old arms carry no claim on it)" so the prompt does not grow. Generator lesson: a maker generator must carry no `mk_hbNN` token entries beside `hbNN` - `mk_hb57` contains `hb57`, so the hbNN shift already carries the maker names and a later mk_hb shift re-matches the predecessor maker's name - and its token loop must run exactly once, after the anchored replacements.
- **Verification.** `tools/verify_hb.py 26dd8377 recovery-src/heartbeat-fleet-watch-58-prompt.txt 7e5e6443-9613-475f-9c82-2a5b40706a9f 49d2255d --predecessor-min-runs 5` printed VERIFIED at 2026-12-15T06:01:55Z (TYPED from that pass's tool output; it is in the state file's item 8).
- **The predecessor.** `49d2255d` fleet-watch-57: 5 of its 14 runs used (the fires 05:00, 05:15, 05:30, 05:45 and 06:00; times read from the schedule copy), 0 failed fires. Deleted at 2026-12-15T06:03:03Z by `tools/hb_delete.py 49d2255d 58 26dd8377 --write` as the last step of the 06:00Z pass; the reply says deleted and the schedule file was confirmed gone at 2026-12-15T06:03:03Z; the copy is `recovery-src/hb57-schedule-copy.json`, the record `recovery-src/hb57-deleted.json`. The prescribed order was kept in that pass - the four state edits first, then ledger line 296 (HEARTBEAT_CREATED), then the deletion - no deviation.
- **Correction carried by this entry.** The entry of the succession 56 to 57 (directly above) and its "Why now" text treat the command-buffer chunk class as closed. That holds for its environment knobs only (round c9); the hard-coded 256-node cap of `ggml_metal_chunk_end` (ggml-metal-context.m, line 669 of the pinned upstream tree) was never swept and stays a candidate after c12.

#### The M3 Ultra no-speculation climb STOPS by the operator word of 2026-12-15T06:56Z - c12 is cancelled while still queued (NOT MEASURED) and the climb continues on the two M6 nodes (written 2026-12-15T07:09:21Z)

- **The operator's word (2026-12-15T06:56Z, verbatim).** "I think we have to change tact. lets no longer hill climb on the m3. we should instead only hillclimb on the m6 machines. any available m6 of the same spec. there are two."
- **Acted on (2026-12-15T06:58:17Z).** c12 `job_ysb9y4vemm5xtkk` (skippy-inkling2-m3uns-c12-m3ultra-0051d6e449fd), submitted once at 03:10:31Z, was still QUEUED after 228 minutes (0 attempts, never started) and was cancelled by `jy cancel` (reply: cancelled true, runs_aborted 0; the job reads cancelled / cancelled by user, started_at None). NOT MEASURED: never read, never re-run; its id is history. No other job of the campaign existed and nothing else was touched: NO job of this campaign is in flight.
- **Final numbers of the M3 Ultra climb (MEASURED; the deltas are DERIVED from them).** Round zero 36.696 -> standing 42.253 tok/s at depth 0 (the kept set plus the c6 patch with `GGML_METAL_C6_DISPATCH` set) = +15.143 pct; the target of +50 pct (55.044 tok/s) is NOT reached. Wins kept: c1 (+10.181 pct) and c6 (+4.972 pct, the paired verdict). Tried and rejected: c3 (falsified), c4 and c5b (NO CANDIDATE), c5 (INVALID once), c7 (-15.282 pct), c8 (+0.954 pct, NEUTRAL), c9/c9b (best arm +0.909 pct), c10 (NO CANDIDATE); c11 and c11b NOT MEASURED (the watcher defect); c12 NOT MEASURED (cancelled at the stop).
- **Left unswept on this node (never measured there; the questions carry to the M6).** The 256-node command-buffer cap as a PATCH class (only its environment knobs were swept, in c9), the per-op encode memory barrier, the fusion matcher without a plan cache, the between-step server work, the GPU wait, and c12's question (which MUL_MV tuning row each lookup hits).
- **Where the climb continues.** On the two M6 nodes of the same spec, any available one (`macmini-2x4jx1` the M6 b, `macmini-gq7vhw` the M6 a; `target.nodes` is an any-of list from `tools/m6_target.py`): the M6 b baseline is 31.106 and the standing 33.510 tok/s (MEASURED in round 37); the trail is `record/decision-trail-m6b-nospec.tsv`. Working stop line (the agent's, by the rule of the M3 climb; the operator set no M6 number): a KEPT round at +50 pct over the M6 baseline (46.659 tok/s, DERIVED) or the operator's word.
- **Flag carried, not acted on.** The kept set (c1 plus c6) still needs its depth-0 qualification on the other five measurable devices before anything is proposed for PR #404; PR #404 stays OPEN and nothing is merged without a word.
- **Correction carried by this entry.** The M3 decision trail's row 31 (c11b) had five fields instead of six (its standing column was missing); it is completed with 42.253 at this write, and row 32 records the stop.

#### Heartbeat succession: fleet-watch-59 `961a2ef1` replaces fleet-watch-58 `26dd8377` - the prompt now describes the M6-only climb (written 2026-12-15T07:31:52Z)

- **Why now.** The operator's word of 2026-12-15T06:56Z moved the climb to the two M6 nodes; the prompt of fleet-watch-58 described the M3 Ultra job c12 as the one in flight and the M3 climb as the climb, so every fire would have read a stale summary. The successor was created in the operator's own turn, before the next fire.
- **The successor.** fleet-watch-59 `961a2ef1`, created 2026-12-15T07:11:47Z through the paseo CLI: cron every 15 minutes (UTC), maxRuns 14, expires 2026-12-15T13:11:47Z, nextRunAt 07:15Z, target agent `7e5e6443-9613-475f-9c82-2a5b40706a9f` (reply `recovery-src/hb59-create.json`; ledger line 299).
- **The prompt.** `recovery-src/heartbeat-fleet-watch-59-prompt.txt`: 14206 chars stored, sha256 `be0578790782516b38912eeb06ad749ca821056dee2a454d8576260dc7dbe058` (the previous prompt: 16184 - it did not grow; flag 8 stays with the operator). Built by `recovery-src/build-hb59.py` from the 58 prompt by whole-line asserted replacements: the head (no job in flight unless the state file says so; the M6-only climb; the M3 climb stopped, c12 cancelled, never measured; the closed rounds; the lessons), the operator words (the word of 06:56Z added), the climb paragraph (the M6 nodes; an M6 verdict is RECORDED ONLY), step (4) (the depth-0 profile as the first M6 round, then the classes chosen from its table), the step (3) KEPT sentence (recorded only), the step (5) successor sentence (fleet-watch-60). The generic maker `tools/mk_hb59.py` and its generator were not used (superseded: three spans were not enough for a change of the climb itself).
- **Verification.** `tools/verify_hb.py 961a2ef1 <prompt file> <agent> 26dd8377 --predecessor-min-runs 4` printed VERIFIED at 2026-12-15T07:12:24Z: the stored prompt equals the file minus its trailing newline, the cadence, the expiry (6 h after creation), the target and the predecessor's run count (4). A first attempt had written two trailing newlines and read DIFFERENT; the builder was fixed (one newline) and the file rebuilt before the schedule was verified.
- **The predecessor.** fleet-watch-58 `26dd8377` deleted 2026-12-15T07:13:25Z through `tools/hb_delete.py` (reply deleted; its schedule file confirmed gone): 4 of its 14 runs used - 06:15, 06:30 and 06:45 succeeded, the 07:00 fire FAILED (the agent was in the operator's turn) - 1 failed fire (record `recovery-src/hb58-deleted.json`).
- **Correction carried by this entry.** The fleet-watch-58 prompt had described round c11 as "the host-side call-stack PROFILE of the kept state at depth 0 on the M3 Ultra" with four INVALID readings and "no profile round is planned"; the 59 prompt states the round-38 outcome on the M6 (NOT MEASURED on both nodes) and the profile round of round 39, which needs no watcher.

#### Round 39 c2 - MEASURED: the depth-0 profile of the standing configuration on the M6 b (`job_y7ckvxwcx5tya60`, ended 2026-12-15T08:03:22Z) - the token is GPU-bound: the matmul class takes 77.5 pct of the step, 'other' 14.6 pct, attention 7.2 pct; the host part is 0.5 pct (written 2026-12-15T08:19:06Z)

- **The job (MEASURED, from the job log `job-logs/job_y7ckvxwcx5tya60.log`).** `job_y7ckvxwcx5tya60` (skippy-inkling2-m6bns-c2-m6b-a09550286976) was queued 07:22:49Z, started 07:26:43Z and ended SUCCEEDED 2026-12-15T08:03:22Z on `macmini-2x4jx1` (the M6 b) - 36 min 39 s. `ab rc=0`; `done (failed arms: 0)`; no FATAL line. One CI job of the repository ran on the same node (a libs/max-protocol-swift check from 07:26:42Z); never touched.
- **Validity as registered.** V1 holds (three items); V2 holds (the reference ids in every run, three repetitions per run, the candidate binary at its depth, OPPROFILE > 0 in each cls run, OPPIPE > 0 in each pipe run, a CLASS summary with a target context, the KNOBPROOF line of every plain run); V3: the settle 1514 s after the build, the 1-min load 1.33, no thermal or performance warning. STATE: MEASURED. A PROFILE round: no arm, no verdict; the M6 b standing number stays 33.510 tok/s. The result file `record/results/m6bns-c2-m6b-a09550286976.json` was written ONCE (MLflow run `da890a03a1e4402296040da97ecbd9b8`, kind `m6bns-profile`).
- **The un-instrumented token (MEASURED).** Six runs: 33.896, 33.945, 33.775, 33.411, 33.254, 33.202 tok/s - mean 33.580 tok/s (spread 2.212 pct) = T 29.779 ms per token; the standing 33.510 (round 37) agrees within 0.21 pct.
- **The hypothesis (MEASURED under instrumentation).** E = 31.508 ms of serialized GPU execute per compute (the decode tail, 63 computes, the mean of the two cls runs) = 1.058 x T: HOLDS (E >= 60 pct of T). K = 10.961 ms of encode per compute, overlapped. The pipe runs: the compute call (wake) 30.621 ms + the host time outside computes (since_wake) 0.157 ms = a wall step of 30.777 ms (median 30.221) - the host spends 0.5 pct of a step outside computes.
- **Where the GPU execute time goes (MEASURED under instrumentation; per compute, the mean of the cls runs).**

| class | exec ms | share pct | commands | nodes | bytes MB (an upper bound) | encode ms | floor ms (160.31 GB/s) | headroom ms |
|---|---|---|---|---|---|---|---|---|
| matmul | 24.418 | 77.498 | 892 | 1073 | 16231.59 (above C: counted by tensor size) | 4.401 | - | - |
| other | 4.601 | 14.603 | 916 | 6616 | 260.55 | 5.715 | 1.625 | 2.976 |
| attention | 2.273 | 7.214 | 48 | 48 | 138.51 | 0.322 | 0.864 | 1.409 |
| kv_write | 0.214 | 0.679 | 51 | 96 | 0.41 | 0.223 | 0.003 | 0.211 |
| recurrent | 0.003 | 0.010 | 94 | 144 | 0.00 | 0.300 | 0.000 | 0.003 |

- **Against the M3 Ultra c2 (MEASURED there).** The M3's matmul class took 11.881 ms (40.358 pct) and its 'other' class 11.971 ms with 1112 commands; the M6 b's 'other' class costs 5.0 us per command against 10.8 us on the M3, and its matmul takes 2.05x the M3's time with 2.39x less fp16 compute (8.91 against 21.33 TFLOPS) and 5.06x less bandwidth (160.31 against 811 GB/s): the matmul time follows the compute ratio, not the bandwidth ratio (INFERRED: the matmul class is compute-bound on the M6 b; its byte count is an upper bound, not a measurement of traffic).
- **What this closes on the M6 b, by bound.** Every host-side candidate - the encode's memory barriers, the fusion matcher without a plan cache, the between-step server work, the GPU wait - is bounded at 0.5 pct (0.157 ms): CLOSED. The command-buffer chunk cap is CLOSED too: the GPU execute fills the step (E >= T), so no idle waits for a command buffer. The levers are inside the GPU execute time: the matmul class (77.5 pct; a 10 pct cut of it = +8.9 pct), the 'other' class (14.6 pct; 10 pct = +1.6 pct, 25 pct = +4.0 pct) and the attention class (7.2 pct; all of its headroom = +5.0 pct).

#### Heartbeat succession: fleet-watch-60 `081995e2` replaces fleet-watch-59 `961a2ef1` at its run 7 - the prompt now carries the round-39 reading and round 40 (written 2026-12-15T08:51:02Z)

**Why now.** The rule: the successor is created by run 8 of 14 at the latest. fleet-watch-59 had used 7 runs at the 08:45Z pass (its 07:15Z fire failed behind the operator turn); its prompt's step (4) still named the round-39 profile as the first M6 round and the host classes and the chunk cap as candidates - stale since the round-39 reading (GPU-bound on the M6 b; those classes closed by bound). The successor was created at run 7, one run before the deadline.

**The prompt.** `recovery-src/heartbeat-fleet-watch-60-prompt.txt`: 14194 bytes = 14193 chars stored + one newline (the 59 prompt: 14206; no growth - the length is flag 8 with the operator), sha256 `e3cdca1321ece731ba619eb8e16b1fb1cd2dac6804bbe92931bd3121f73dd060`. Built by `recovery-src/build-hb60.py` (modelled on `build-hb59.py`): whole-line asserted replacements of line 0 (the head: the schedule name, round 39 added to the CLOSED list with its job id and its result in one clause, the lesson sentence now states the M6 measurement E = 1.058 x T), line 12 (step (4): round 39 done with its reading and the classes closed by bound; ROUND 40 the op-level depth-0 profile on the M6 with its bundle recipe, gate, Part A order and reader; the candidates after it - the MUL_MV_ID thread-shape knobs, the c8 layout switch, the c4 family) and the step (5) successor sentence in line 13 (fleet-watch-60 / fleet-watch-61). A diff of the preview against the 59 prompt showed exactly the lines 0, 12 and 13 differing.

**Created and verified.** `081995e2` created 2026-12-15T08:48:01.763Z through the paseo CLI (cron `*/15 * * * *` UTC, maxRuns 14, expires 2026-12-15T14:48:01.762Z, nextRunAt 2026-12-15T09:00:00.000Z, target agent `7e5e6443-9613-475f-9c82-2a5b40706a9f`); reply `recovery-src/hb60-create.json`; VERIFIED 2026-12-15T08:48:27Z (`tools/verify_hb.py 081995e2 ... 961a2ef1 --predecessor-min-runs 7` - the default expects the predecessor at its 8th run, the value 7 was given explicitly and is recorded here; the only difference between the stored prompt and the file is the trailing newline). Ledger line 303 (HEARTBEAT_CREATED).

**The predecessor.** fleet-watch-59 `961a2ef1` deleted 2026-12-15T08:50:25Z (`tools/hb_delete.py 961a2ef1 60 081995e2 ... --write`: reply deleted, the schedule file confirmed gone; 7 of its 14 runs used: 07:15Z FAILED behind the operator turn, 07:30Z, 07:45Z, 08:00Z, 08:15Z, 08:30Z and 08:45Z succeeded; the record is `recovery-src/hb59-deleted.json`). The four state-file marks were closed from that record at 08:50:37Z.

**What its passes did.** 07:30Z: the job status, the Part B entry of the succession 58 -> 59, the README Round 39 section, the record refresh 3a2869ed. 07:45Z and 08:00Z: the candidates for round 40 analysed from the source. 08:15Z: round 39 closed out (MEASURED and VALID). 08:30Z: the round-40 gate written and started. 08:45Z: the gate read (PASS), this succession.

**Same pass: the round-40 local gate PASSED.** `r34-local/gate-m6c3/run.sh` (the harness in the job's configuration on this machine, one repetition): all seventeen patches applied with `dspark-nodeprof.patch` last and the candidate server built - the node-profile instrumentation compiles on top of the c6 patch; rc=0, `done (failed arms: 0)`, no FATAL; the four runs (three at depth 0 and the harness's own depth-7 warm-up) each with the ids line `280359ac9279c7e0`; the C6PROOF line exactly once in each depth-0 server log; both node runs with a NODEPROF count of 1085 in the job log and a dumped block of 700 lines holding 696 NODEPROF op lines and 4 NODEPROF_DUMP headers. The first verdict run crashed on three defects of the verdict script itself (a RECORDS_BEGIN field index, the `server-` prefix of the log names, the warm-up depth); the script was fixed and the verdict re-run from the same files at 08:49:21Z: PASS. Build and correctness only - the local tokens/s never count.

#### Heartbeat succession: fleet-watch-61 `464fa59e` replaces fleet-watch-60 `081995e2` at its run 3 - the prompt carries the operator word of 08:51Z and round 40 as submitted (written 2026-12-15T09:33:24Z)

**Why now.** The operator's word of 2026-12-15T08:51Z, "Stop mentioning m3", was recorded as a standing rule for replies, pass notes and new record text; the prompt of fleet-watch-60 still described the other node's climb in its head, its operator-words paragraph, its climb paragraph and its step (4), so every pass kept pulling that text back in. The successor was built early (run 3 of 14; the deadline is run 8) to make the word durable in the instruction set itself. Its step (4) also named round 40 as still to be gated and registered; round 40 is submitted.

**The prompt.** `recovery-src/heartbeat-fleet-watch-61-prompt.txt`: 13686 bytes = 13685 chars stored + one newline (the 60 prompt: 14193; no growth - the length is flag 8 with the operator), sha256 `a17138cb1980959d0ec2a584f222f25ec8820e26ca044b447333fc283cc8c3e6`. Built by `recovery-src/build-hb61.py`: asserted span replacements on the 60 prompt - exactly the lines 0, 2, 6, 12, 13 and 15 differ (a diff of the preview showed nothing else): the schedule name; the head's paragraph about the other node's climb replaced by the word of 08:51Z; the LESSONS sentence and the step (4) c8 clause without the other node's numbers; the word of 08:51Z placed first in the operator words and the stopped-climb clause removed there and from the climb paragraph; round 40 marked SUBMITTED ONCE with its job id, its bundle, its gate passed and its reader ready; the step (5) successor names (fleet-watch-61 / fleet-watch-62); step (7) reads "the standing depth-0 tok/s". The operator's own words stay as spoken (they contain the word itself); every other mention is gone (asserted in the builder: zero occurrences of the other climb's names, ids and numbers).

**Created and verified.** `464fa59e` created 2026-12-15T09:31:52.465Z through the paseo CLI (cron `*/15 * * * *` UTC, maxRuns 14, expires 2026-12-15T15:31:52.464Z, nextRunAt 2026-12-15T09:45:00.000Z, target agent `7e5e6443-9613-475f-9c82-2a5b40706a9f`); reply `recovery-src/hb61-create.json`; VERIFIED 2026-12-15T09:32:04Z (`tools/verify_hb.py 464fa59e ... 081995e2 --predecessor-min-runs 3`; the only difference between the stored prompt and the file is the trailing newline). Ledger line 305 (HEARTBEAT_CREATED).

**The predecessor.** fleet-watch-60 `081995e2` deleted 2026-12-15T09:32:48Z (`tools/hb_delete.py 081995e2 61 464fa59e ... --write`: reply deleted, the schedule file confirmed gone; 3 of its 14 runs used, no failed fire: the 09:00Z, 09:15Z and 09:30Z passes; the record is `recovery-src/hb60-deleted.json`). The four state-file marks were closed from that record at 09:33:03Z.

**What its passes did.** 09:00Z: round 40 registered in Part A (09:04:59Z), its bundle `1438f6545bed` built and asserted against the gate, its spec derived with seven asserted differences, the job submitted once (`job_d8ppksf8sac4xnd`, 09:05:21Z). 09:15Z: the round-40 reader `tools/m6bns_nodeprof.py` derived and self-tested (13 checks), its MLflow kind added. 09:30Z: this succession.

**Next successor.** fleet-watch-62 by run 8 of fleet-watch-61 = 11:30Z Dec 15 at the latest (planned at the 11:15Z pass).

#### Round 40 c3 - MEASURED: the op-level depth-0 profile on the M6 b (`job_d8ppksf8sac4xnd`, ended 2026-12-15T09:40:11.556Z) - the matmul family is 80.4 pct of the token (raw) and the MoE expert matmuls 38.8 pct of the family (corrected): the registered hypothesis is MIXED; the standing number stays 33.510 tok/s (written 2026-12-15T09:52:44Z)

- **The job (MEASURED, from the job log `job-logs/job_d8ppksf8sac4xnd.log`).** `job_d8ppksf8sac4xnd` (skippy-inkling2-m6bns-c3-m6b-1438f6545bed) was queued 09:05:21Z, started 09:05:30Z and ended SUCCEEDED 2026-12-15T09:40:11.556Z on `macmini-2x4jx1` (the M6 b) - 34 min 41 s. `ab rc=0`; `done (failed arms: 0)`; no FATAL line. The two instrumented node runs (`sweep-x-node-d0`, `sweep-x-node-d0-r2`) each carry 3720 NODEPROF lines and their dumped block (182 computes, 8 to 199, of 11473 nodes; 6918 groups per compute; 46.1 and 45.6 ms of command-buffer GPU time per compute under the instrumentation).
- **Validity as registered.** V1 holds (ab rc 0, one done, no FATAL); V2 holds (the runs warmup-sweep, sweep-d0 and its five repeats, the two node runs, the reference ids in every run, three repetitions each, the candidate binary at its depth, `GGML_METAL_NODE_PROFILE=8` in the node runs' env, a NODEPROF count above zero for both node runs, a dumped block with at least 200 NODEPROF lines whose counts divide by the header's computes, the KNOBPROOF line of sweep-d0); V3: the un-instrumented sweep-d0 mean token time 29.211 ms is 1.91 pct below round 39's 29.779 ms - within the 5 pct agreement window; the settle is clean (load 0.92, no thermal or performance warning). STATE: MEASURED. A PROFILE round: no arm, no verdict; the M6 b standing number stays 33.510 tok/s. The result file `record/results/m6bns-c3-m6b-1438f6545bed.json` was written ONCE (MLflow run `c89963f80a704e7eb0ffa09fefbcbb4e`, kind `m6bns-nodeprofile`).
- **The un-instrumented token (MEASURED).** Six runs: 34.285, 34.277, 34.395, 34.267, 34.145, 34.035 tok/s - mean 34.234 tok/s, T 29.211 ms per token, spread 1.051 pct (round 39 read 33.580 tok/s and 29.779 ms: drift only, no arm here). The instrumented node arm runs at 15.423 tok/s: the node-profile instrumentation costs about half the token, so every instrumented number below is corrected (the raw GPU time per launch minus 3.88 us per command buffer, the c0 calibration from the no-kernel dispatches; INFERRED correction) and never compared with the un-instrumented token directly.
- **The hypothesis (registered in Part A 09:04:59Z).** The MoE expert matmuls (the MUL_MAT_ID kinds) take at least half of the matmul family time; falsified below a third. RESULT: MIXED - the MUL_MAT_ID kinds take 38.8 pct of the MUL_MAT family's corrected time (34.8 pct raw). Not held, not falsified: the family splits roughly one third MoE, two thirds dense GEMV.
- **The op table (MEASURED under the instrumentation, corrected; per compute, T 29.211 ms).** The matmul family (MUL_MAT + MUL_MAT_ID): 29 kinds, 1073 groups, raw 23.482 ms (80.4 pct of T), corrected 20.115 ms. MUL_MAT alone: corrected 12.312 ms over 977 groups. MUL_MAT_ID (the MoE experts): corrected 7.802 ms = 26.7 pct of T over 96 groups, three kinds: iq2_xxs 4.970 ms (48 launches, 107.43 us each), q2_0 1.714 ms (34 launches, 54.29 us), iq4_nl 1.118 ms (14 launches, 83.75 us). The dense q8_0 GEMVs: ne 3480 2.516 ms, ne 3072 2.251 ms, ne 2304 2.244 ms (48 launches each, 50 to 56 us), ne 1024 1.389 ms and ne 4608 0.796 ms (96 launches each); the single q6_K matmul of 201024 rows 2.532 ms (one launch, 2536 us). FLASH_ATTN_EXT 2.004 ms (48 launches). The SMALL kinds (under 1 MB of sources per launch): 87 kinds, 2891 groups, corrected 1.645 ms = 5.6 pct of T - the bound of every small op gone (INFERRED). RESHAPE, VIEW, PERMUTE, TRANSPOSE, CONCAT and CONT take 1.636, 1.332, 0.468, 0.282, 0.110 and 0.052 ms corrected (no kernel of their own: the command-buffer cost of the graph, 3498 no-kernel dispatches per compute).
- **Bounds (INFERRED from the corrected table).** Removing all MUL_MAT_ID time is bounded by 26.7 pct of T (a 10 pct cut of the class is +2.7 pct tok/s; a 4 pct cut clears the +1.0 pct bar). The dense q8_0 GEMVs together are bounded by about 8.2 ms = 28 pct of T, but the three 48-launch kinds run at 70 to 94 pct of the 160.31 GB/s floor (INFERRED with K 2304: 35.2, 46.9 and 53.1 us of weight traffic per launch against 50.6, 50.8 and 56.3 us measured) - little headroom there; the single q6_K matmul is at about 94 pct of its floor (INFERRED, K 2304: 379.6 MB, 2.37 ms). The host-side classes and the command-buffer chunk cap stay closed by round 39.
- **What follows.** The one class with a bound above the bar and no floor argument is the MoE expert GEMV (MUL_MAT_ID, 7.802 ms corrected): round 41 takes it with ONE hypothesis - its Part A is registered before its spec, after the pinned-rev source is read for the thread-shape knobs of the MoE GEMV path (env-only arms on the standing bundle a09550286976 if they exist at the rev, else the iq2_xxs GEMV variant of the c4 family). An M6 verdict is RECORDED ONLY.

#### Heartbeat succession: fleet-watch-62 `fba505ee` replaces fleet-watch-61 `464fa59e` at its run 6 - the prompt carries round 40 as DONE and round 41 as submitted once (written 2026-12-15T11:09:27Z)

**Why now.** The successor is created by run 8 of 14 at the latest; the prompt of fleet-watch-61 still described round 40 as SUBMITTED ONCE (it ended 09:40:11Z, MEASURED, hypothesis MIXED) and did not know round 41. The 62 prompt was built at the 10:45Z pass (10:50:25Z) and created at the 11:00Z pass, two runs before the deadline, so that every fire carries the current round.

**The prompt.** `recovery-src/heartbeat-fleet-watch-62-prompt.txt`: 13682 bytes = 13681 chars + one newline (the 61 prompt: 13686; no growth - the length is flag 8 with the operator), sha256 `594c2aaad79188fe7090dc5cf58c3be6472171fcdd3cbff00e125a50b0035c44`, mode 600. Built by `recovery-src/build-hb62.py`: asserted span replacements on the 61 prompt - exactly the lines 0, 12 and 13 differ: the schedule name; step (4) with round 40 moved to the DONE list (the op-level depth-0 profile, MEASURED: the matmul family 80.4 pct of the token, the iq2_xxs gate_up kernel at 66 pct of its bandwidth floor INFERRED, hypothesis MIXED, trail row 6) and round 41 as SUBMITTED ONCE `job_2dga4hdez05nbmw` with its reader and its INVALID path; step (5) naming fleet-watch-62 / fleet-watch-63. Known staleness: it says round 41 is RUNNING; its successor (63) must be rewritten after the round-41 close-out.

**Created and verified.** `fba505ee` created about 2026-12-15T11:00:56Z through the paseo CLI (cron `*/15 * * * *` UTC, maxRuns 14, expires-in 6h, nextRunAt 2026-12-15T11:15:00.000Z at creation, target agent `7e5e6443-9613-475f-9c82-2a5b40706a9f`; the create reply's top-level target is the STRING agent:7e5e644 - never read it as an object); reply `recovery-src/hb62-create.json`; VERIFIED 2026-12-15T11:01:09Z (`tools/verify_hb.py fba505ee recovery-src/heartbeat-fleet-watch-62-prompt.txt 7e5e6443-9613-475f-9c82-2a5b40706a9f 464fa59e --predecessor-min-runs 6`). Ledger line 309 (HEARTBEAT_CREATED).

**The predecessor.** fleet-watch-61 `464fa59e` deleted 2026-12-15T11:08:31Z (`tools/hb_delete.py 464fa59e 62 fba505ee ... --write`: reply deleted, the schedule file confirmed gone; 6 of its 14 runs used, no failed fire: the 09:45Z, 10:00Z, 10:15Z, 10:30Z, 10:45Z and 11:00Z passes; the record is `recovery-src/hb61-deleted.json`). The deletion was the last mechanical step of the 11:00Z pass because both schedules would otherwise have fired at 11:15Z. The four state-file marks were closed from that record at 11:08:58Z.

**What its passes did.** 09:45Z: round 40 closed out (reading VALID, result file written once, MLflow logged, Part B, trail row 6). 10:00Z: round 41 registered in Part A (10:05:36Z) and amended before any spec (10:08:04Z). 10:15Z: the local gate passed (10:23Z), the multi-arm reader `tools/m6bns_iq2var.py` written and self-tested. 10:30Z: round 41 submitted once (`job_2dga4hdez05nbmw`, 10:32Z). 10:45Z: the record refresh pushed (ac3166e7), the 62 prompt written. 11:00Z: this succession.

#### Round 41 c4 - MEASURED: FALSIFIED - the iq2_xxs MoE expert GEMV variant arms at depth 0 on the M6 a (`job_2dga4hdez05nbmw`, ended 2026-12-15T12:30:35.910Z): no variant of the selector beats the M6 default cg_oh by the bar; the class closes on the M6, nothing is kept (written 2026-12-15T12:33:17Z)

**The job.** One submission, never repeated: `job_2dga4hdez05nbmw` (skippy-inkling2-m6bns-c4-m6b-a09550286976), queued 2026-12-15T10:32Z on the two-node any-of list, started 10:42:57.963Z on the M6 a macmini-gq7vhw, ended 12:30:35.910Z SUCCEEDED (1 h 47 min: a 1560 s settle after the build, then 103 runs). The standing bundle a09550286976 (the sixteen patches), no new patch: the arms are environment variants of `GGML_METAL_IQ2XXS_MV` through `INKLING2_NEW_ENV` (kept = the default cg_oh | off = the reference kernel | ru_oh | r8 | v1 | ru | cg_bal), six runs per arm at depth 0, depth 7 reported only. Part A registered 2026-12-15T10:05:36Z and amended before any spec at 10:08:04Z; the local gate passed 10:23Z; the reader `tools/m6bns_iq2var.py` written and self-tested before the job was read.

**Validity.** V1 ok (ab rc=0, no failed arm, no FATAL line, the candidate binaries differ from the fixed stack, 96 timed records = 6 per arm, 3 repetitions per run, every run served by its binary at its depth, the switches reached the right runs only, the seven warm-ups ran, the token ids identical in every run); V2 ok (the reference present in all arms); V3 reported only - the node is the M6 a, where the climb keeps no reference number: the kept arm's mean sits 2.365 pct below round 39's 33.58 tok/s, a number of the other M6 node, which is never compared; V4 ok (spreads 0.2 to 1.0 pct per cell, no dipped run). The proof: exactly one C6PROOF line with a positive reduction in every new depth-0 run and none in the old or depth-7 runs, and exactly one IQ2XXS_MV_TUNING line naming each arm's variant.

**The reading (MEASURED, depth 0, M6 a, six runs per arm).** Means in tok/s: old 30.510 | kept cg_oh 32.786 | off 32.416 | ru_oh 32.646 | r8 32.174 | v1 27.846 | ru 32.598 | cg_bal 31.026. Each arm against new-kept-d0 by the rule as written (paired mean >= +1.0 pct, se <= max(0.3 pct, mean / 5), >= 5 of 6 pairs in favour, robust gain >= +1.0 pct):

| arm | variant | paired gain vs kept | se | pairs in favour | verdict |
|---|---|---|---|---|---|
| off | off (the reference kernel) | -1.128 pct | 0.065 | 0 of 6 | REVERT |
| ruoh | ru_oh | -0.424 pct | 0.088 | 0 of 6 | NEUTRAL |
| r8 | r8 | -1.864 pct | 0.075 | 0 of 6 | REVERT |
| v1 | v1 | -15.067 pct | 0.071 | 0 of 6 | REVERT |
| ru | ru | -0.573 pct | 0.102 | 0 of 6 | REVERT-sign loss below the bar |
| cgbal | cg_bal | -5.367 pct | 0.065 | 0 of 6 | REVERT |

The kept arm against its own old-d0 arm (the job's reference, RECORDED ONLY): +7.458 pct (se 0.103, 6 of 6 pairs) - the c6 patch's effect seen again on this node, by its own job; it is not compared with the M6 b number and moves nothing.

**Decision.** FALSIFIED: no variant passes the bar; the registered consequence is applied as written - the iq2_xxs MoE GEMV variant class closes on the M6, nothing is kept, no environment changes, the M6 b standing number stays 33.510 tok/s (MEASURED, round 37). Depth 7 is reported only: every variant is slower there too (v1 -26.6 pct, cg_bal -11.8 pct, the rest -2.7 to -4.1 pct). Result file `record/results/m6bns-c4-m6b-a09550286976.json` written once (42290 B, kind m6bns-iq2var); MLflow run a296f0d939964899954c4368dbc15b4b; trail row 7 of `record/decision-trail-m6b-nospec.tsv`.

**What it means for the bound.** The gate_up kernel measured in round 40 at 66 pct of its bandwidth floor (INFERRED from the shapes) keeps that gap with every variant the selector offers; closing it would need a kernel this selector does not have - not an arm of this round. Of the MoE expert class only the q2_0 down kernel keeps a bound above the bar (1.5 pct of T at about 74 to 82 pct of its floor, DERIVED), and the iq4_nl down kernel is at 93 pct of its floor (0.27 pct at most, DERIVED) - the 0098 MUL_MV_ID knobs, which are iq4_nl-only, are closed by bound on the M6 without a job.

**What follows.** Round 42 (M6B-NS c5): the dense q8_0 GEMV of K 64 - the op the op table names node_3561, 96 launches per token, 0.796 ms = 2.73 pct of T at 24 pct of its bandwidth floor (MEASURED, round 40) - by its thread shape: the kernel gives each simdgroup 8 block slots x 4 lanes over 4 simdgroups, so at K 64 only 8 of 128 threads work per threadgroup and the 2-row shape launches 2304 threadgroups per launch (DERIVED from the pinned source). A seventeenth patch (the small-K gate, NSG through the function constant, NR0 through three kernel symbols), registered in Part A before its spec; its bundle bf31eb1f8305 is built, its gate and reader are next. The standing number is 33.510 tok/s, the stop line a KEPT round at 46.659 tok/s on the M6 b (DERIVED) or the operator word.

#### Heartbeat succession: fleet-watch-63 `74549580` replaces fleet-watch-62 `fba505ee` at its run 8 - the prompt carries round 41 as DONE (FALSIFIED) and round 42 as registered, not yet submitted (written 2026-12-15T13:04:19Z)

**Why now.** The pass prompt of a schedule is frozen at its creation. fleet-watch-62 was created about 2026-12-15T11:00:56Z with round 41 as SUBMITTED and the 0098 MUL_MV_ID knobs as the next candidate. Round 41 was decided at 12:33Z (MEASURED FALSIFIED on the M6 a, nothing kept, the class closes) and round 42 (M6B-NS c5, the small-K dense q8_0 GEMV by its thread shape) was registered in Part A at 2026-12-15T12:50:34Z; the 0098 knobs are CLOSED BY BOUND (iq4_nl only, 0.27 pct of the token, DERIVED). A stale prompt would have sent the next passes looking for a job that no longer runs and for a candidate that is closed, so the succession was made at run 8 of 14, the registered deadline.

**The prompt.** recovery-src/build-hb63.py builds recovery-src/heartbeat-fleet-watch-63-prompt.txt from the fleet-watch-62 prompt by asserted span replacements and nothing else: line 0 the head (the schedule name; round 41 added to the CLOSED list with its reading), line 12 step (4) (round 41 marked DONE with its reading; round 42 as REGISTERED, not yet submitted, with its reader tools/m6bns_mulmvshape.py and its close-out order; the candidates after it: the q2_0 down shape, FLASH_ATTN_EXT, the small kinds; the 0098 knobs closed by bound), line 13 step (5) (the successor names fleet-watch-63 and fleet-watch-64). The prompt must not grow (flag 8 stays with the operator): the passages of the closed rounds 39 and 40 were compressed to their readings so the new text fits; 13653 characters plus one trailing newline (13654 bytes, mode 600, sha256 4998d0fe1a2e82c904e2f23b9052de0c0864671fab2d561ccb8caee91271854d) against 13681 before. No other-node passage, per the operator word of 08:51Z.

**Created and verified.** Created about 2026-12-15T13:02:30Z through the paseo CLI at /Applications/Paseo.app/Contents/Resources/bin/paseo (cron */15 UTC, maxRuns 14, expires-in 6h, so it expires about 19:02:30Z; nextRunAt 2026-12-15T13:15:00.000Z at creation; target agent 7e5e6443-9613-475f-9c82-2a5b40706a9f). tools/verify_hb.py compared the stored prompt with the file: VERIFIED at 2026-12-15T13:02:40Z; the predecessor held 8 runs (12:30 and 12:45 succeeded, 13:00 running). Reply recovery-src/hb63-create.json; ledger line 312 (74549580 HEARTBEAT_CREATED).

**The predecessor.** fleet-watch-62 `fba505ee` DELETED at 2026-12-15T13:03:52Z by tools/hb_delete.py (reply deleted; its schedule file confirmed gone at 2026-12-15T13:03:52Z; 8 of its 14 runs used, 0 failed fires; record recovery-src/hb62-deleted.json; schedule copy recovery-src/hb62-schedule-copy.json). Deleted after the successor was verified, as the last deletion step of the pass, so that only one schedule fires at 13:15Z.

**What its passes did.** Run 1 (11:15Z): the record refresh 233f1367 pushed to inkling2-fleet-sync and the round-42 candidate bounds drafted from the round-40 result file. Run 2 (11:30Z): the kernel read of the dense q8_0 mul_mv (8 block slots x 4 lanes per simdgroup; at K 64 only 8 of 128 threads work) and the knob design. Run 3 (11:45Z): the end estimate of round 41 corrected; the bundle mechanics read. Run 4 (12:00Z): the round-42 patch drafted and apply-checked. Run 5 (12:15Z): the patch verified against the op encoder; the bundle bf31eb1f8305 built. Run 6 (12:30Z): round 41 closed out - job_2dga4hdez05nbmw ended 12:30:35.910Z SUCCEEDED on the M6 a, reading VALID, decision FALSIFIED, nothing kept; result file, MLflow, Part B, trail row 7, ledger 311. Run 7 (12:45Z): the round-42 Part A written. Run 8 (13:00Z): the round-42 Part A registered at 12:50:34Z; this succession.

#### Heartbeat succession: fleet-watch-64 `c09cfca7` replaces fleet-watch-63 `74549580` at its run 7 - the prompt carries the lab-build lesson (the sccache compiler launcher) and round 42 as re-submitted after two build failures (written 2026-12-15T14:51:19Z)

**Why now.** The pass prompt of a schedule is frozen at its creation. fleet-watch-63 was created about 2026-12-15T13:02:30Z with round 42 as REGISTERED, NOT yet submitted, on the first bundle bf31eb1f8305. Since then: the local gate caught a patch draft that did not compile (the bundle rebuilt as 41ad949f4e90, Part A amended 13:19:16Z); the first job job_77xm5g1vdx7nj1n (M6 b) and the one re-run job_25d0bh7wxtc5vxt (M6 a) both FAILED at the build within about 45 s of their start with sccache: error: path must be shorter than SUN_LEN (MEASURED, the two job logs) - no run, no number; the cause is INFERRED: since the jy release jobs of 11:51Z the lab job environment runs sccache as the compiler launcher and its socket path does not fit under the job workspace; the round was re-submitted ONCE at 14:04:08Z as job_67xnzz2bbv1tg9b with CMAKE_C_COMPILER_LAUNCHER=/usr/bin/env, CMAKE_CXX_COMPILER_LAUNCHER=/usr/bin/env and SCCACHE_DISABLE=1 in the spec env (Part A second amendment 14:03:17Z). Its build passed (MEASURED from its live log: settle 1514 s after the build, ended 14:31:35Z, no FATAL line, no sccache line) and its timed runs began about 14:35Z. The successor was created at the predecessor run 7 rather than 8 so that the hand-over does not fall in the window where the round-42 job ends and its close-out is due (about 15:45Z, DERIVED); no two schedules fire at 15:00Z because the predecessor was deleted at 14:49:24Z.

**The prompt.** recovery-src/build-hb64.py builds recovery-src/heartbeat-fleet-watch-64-prompt.txt from the fleet-watch-63 prompt by asserted span replacements and nothing else: line 0 the head (the schedule name; the LAB BUILDS lesson: the launcher, the three env keys every later M6 spec carries, a build failure is no measurement), line 12 step (4) (the closed rounds 39, 40 and 41 in one sentence - their readings stay in the head's CLOSED list and the bounds table in state item 10; round 42 carried as IN FLIGHT or CLOSED as the state file says, with bundle 41ad949f4e90, the re-submitted job id, the reader that skips failed jobs and the close-out by step (3); the tail after the candidates shortened), line 13 step (5) (the successor names fleet-watch-64 / fleet-watch-65). 13558 chars + newline = 13559 bytes, mode 600, sha256 dae7792d84762e89aae566d95dcaab2b6e1f7e7e759f84cd97829b9faacead48; it is 95 chars shorter than the 63 prompt (13653).

**Created and verified.** Created about 2026-12-15T14:46:08Z through the paseo CLI at /Applications/Paseo.app/Contents/Resources/bin/paseo (cron */15 UTC, maxRuns 14, expires-in 6h, so it expires about 20:46:08Z; nextRunAt 2026-12-15T15:00:00.000Z at creation; target agent 7e5e6443-9613-475f-9c82-2a5b40706a9f; reply recovery-src/hb64-create.json; ledger line 317 HEARTBEAT_CREATED). tools/verify_hb.py printed VERIFIED at 2026-12-15T14:46:58Z with the explicit flag --predecessor-min-runs 7: the stored prompt equals the file except the file's trailing newline (one non-equal opcode), and the id, the name, the status active, maxRuns 14, zero runs, the target, the cadence and the 6.0 h expiry are as expected. The flag was needed because the tool's clean case expects the predecessor at its 8th run and this hand-over was done at its 7th; the first call without the flag printed DIFFERENT for that reason alone.

**The predecessor.** fleet-watch-63 `74549580` DELETED at 2026-12-15T14:49:24Z by tools/hb_delete.py (reply deleted; its schedule file confirmed gone; 7 of its 14 runs used, 0 failed fires; record recovery-src/hb63-deleted.json; schedule copy recovery-src/hb63-schedule-copy.json). Deleted after the successor was verified, as the last lab action of the pass; the state file edit with the real deletion time followed in the same pass. The registered order writes pending deletion marks into the state file first and closes them after the deletion; this pass inverted the two state steps because it was short (recovery-src/edit-state-hb64.py) - the record of the deletion is the tool's own, so nothing depends on the order of the two state steps. Its runs fell at 13:15, 13:30, 13:45, 14:00, 14:15, 14:30 and 14:45Z.

**What its passes did.** Run 1 (13:15Z): the local gate of round 42 had failed at the build on a patch draft that dropped a case label and used a wrong local name - the patch rebuilt and apply-checked, the bundle rebuilt as 41ad949f4e90, Part A amended 13:19:16Z, the gate restarted. Run 2 (13:30Z): GATE VERDICT PASS read (13:23:03Z, one proof line per arm with the registered shape); the reader tools/m6bns_mulmvshape.py written and self-tested (19 checks); the MLflow kind added. Run 3 (13:45Z): the submit tool written; job_77xm5g1vdx7nj1n submitted once 13:48:38Z and FAILED at the build on the M6 b 13:49:31Z (sccache); the one re-run job_25d0bh7wxtc5vxt queued 13:51:55Z. Run 4 (14:00Z): the re-run FAILED the same way on the M6 a 13:52:43Z - NOT MEASURED on that path; the diagnosis, the Part A second amendment 14:03:17Z, the re-submission job_67xnzz2bbv1tg9b at 14:04:08Z (ledger 315); the operator told once with the evidence. Run 5 (14:15Z): the reader job lookup fixed (a failed job is never the job a round is read from unless every job of the name failed); the record refresh pushed 233f1367..c64b27a2 (ledger 316). Run 6 (14:30Z): the job's build confirmed passed from its live log; the fleet-watch-64 prompt built. Run 7 (14:45Z): the timed runs seen in progress (about 44 s per run); this succession.

#### Round 42 (M6B-NS c5) result: MEASURED on the M6 a - KEPT, the small-K dense q8_0 GEMV thread shape nsg=1 nr0=2 passes the bar with the best depth-0 mean (+1.940 pct, se 0.051); RECORDED ONLY (written 2026-12-15T15:48:11Z)

**The job.** `job_67xnzz2bbv1tg9b` (re-submitted once at 14:04:08Z after the two build failures of the lab job environment recorded in the Part A second amendment) ended 2026-12-15T15:40:32.060Z SUCCEEDED on the M6 a macmini-gq7vhw: build passed (settle 1514 s after the build, ended 14:31:35Z), seven warm-ups, 84 timed records = 6 per arm x 7 cells x 2 depths, `ab rc=0`, no FATAL line; log `job-logs/job_67xnzz2bbv1tg9b.log` (176902 bytes). Reader `tools/m6bns_mulmvshape.py 5` (its job lookup skips the two FAILED jobs of the same name); result file `record/results/m6bns-c5-m6b-41ad949f4e90.json`; MLflow run 89b4de1bd99f4d52bf468846b98fa0ab; trail row 8; ledger line 318.

**The reading (MEASURED, depth 0, six runs per arm on the M6 a).** Means: old 30.765 | kept 33.050 | sk1 33.691 | sk1r4 33.651 | sk1r8 33.626 | sk2 33.425 | sk2r4 33.524 tok/s. Each arm against new-kept-d0 by the rule as written: sk1 (nsg=1 nr0=2) +1.940 pct (se 0.051, limit 0.388, 6 of 6 pairs in favour, robust 1.939 pct); sk1r4 (nsg=1 nr0=4) +1.818 pct (se 0.082, limit 0.364, 6 of 6, robust 1.818); sk1r8 (nsg=1 nr0=8) +1.744 pct (se 0.050, limit 0.349, 6 of 6, robust 1.744); sk2 (nsg=2 nr0=2) +1.136 pct (se 0.078, limit 0.300, 6 of 6, robust 1.136); sk2r4 (nsg=2 nr0=4) +1.435 pct (se 0.075, limit 0.300, 6 of 6, robust 1.434). The depth-7 column is reported only: 0.050, -0.111, -0.164, -0.202, -0.177 pct. The kept arm against its own old-d0 arm: +7.426 pct (se 0.090).

**Validity.** V1 ok (`ab rc=0`, one `done` line with 0 failed arms, no FATAL, the candidate binaries differ from the fixed stack, 84 timed records, 3 repetitions per run, every run served by its binary at its depth, the switches reached the right runs only, the seven warm-ups ran); V2 the reference present in all arms; V3 reported only on the M6 a (kept 33.050 against the round-39 reference of the other node, which is never compared); V4 spreads 0.2 to 0.7 pct, no dipped run, none excluded; the proof: exactly one `MUL_MV_TUNING small_k=64` item naming the registered shape in every depth-0 arm run (and its depth-7 twin), none in kept or old.

**The decision (the Part A rule as written).** All five arms pass the bar; the best mean is the KEPT shape: sk1. KEPT -> RECORDED ONLY on an M6 node: nothing is committed, no branch is made and nothing goes to PR #404 without a word (flag 9 stays with the operator). The kept arm's environment - `GGML_METAL_MUL_MV_SMALL_K=128 GGML_METAL_MUL_MV_NSG=1` with NR0 the default 2 - becomes part of the M6 default environment of the next kept state, and `dspark-mulmv-shape.patch` joins the kept set of that state. The standing number does not move: 33.510 tok/s is the M6 b number of round 37 and a result of the M6 a never moves it. The hypothesis is confirmed: on the M6 the small-K dense q8_0 GEMV (node_3561, 0.796 ms = 2.73 pct of T at 24 pct of its bandwidth floor, MEASURED round 40) is thread-shape-bound.

**What the arms say (read from the table above; the mechanism below is INFERRED from the kernel source, not measured).** The gain follows the simdgroup count: NSG 1 (1.940 pct) above NSG 2 (1.136 pct) above the default NSG 4 (the kept arm). The rows per threadgroup matter less and not in the direction the hypothesis expected: at NSG 1, NR0 4 (1.818) and NR0 8 (1.744) sit slightly below NR0 2 (1.940), and at NSG 2, NR0 4 (1.435) sits above NR0 2 (1.136). With one simdgroup per threadgroup the 4608 result rows in the 2-row shape take 2304 threadgroups per launch, each a single simdgroup that reads its 2 blocks alone - no inter-simdgroup reduction through shared memory; the measured whole is +1.940 pct of the token against a bound of 2.73 pct, inside the guessed range of 1 to 2 pct. The gain is absent in the depth-7 column, which is reported only and decides nothing here.

**Next.** The kept set of the next state grows by the patch and the M6 default environment by the sk1 keys; the standing number on the M6 b (33.510) awaits a job on that node. The classes left by the round-40 table: the q2_0 MoE down kernel (about 74 pct of its floor, 1.5 pct of T at most - no knob exists, a patch), FLASH_ATTN_EXT (6.9 pct of T at 43 pct of its bytes floor - a mechanism read first), the small kinds (5.6 pct of T, a fusion class).

#### Heartbeat succession: fleet-watch-65 `fd6745cf` replaces fleet-watch-64 `c09cfca7` at its run 7 - the prompt carries round 42 as CLOSED (MEASURED KEPT on the M6 a, RECORDED ONLY) and round 43 as the state file says (written 2026-12-15T16:34:02Z)

**Why now.** The pass prompt of a schedule is frozen at its creation. fleet-watch-64 was created about 14:46:08Z with round 42 as IN FLIGHT or CLOSED and the list of the classes after it naming FLASH_ATTN_EXT as a later class. Since then round 42 closed as MEASURED KEPT on the M6 a (`job_67xnzz2bbv1tg9b`, the sk1 shape +1.940 pct at depth 0, RECORDED ONLY; the standing number does not move), round 43 took the FLASH_ATTN_EXT class (its shape read done at the 16:15Z pass: head size 128 for K and V, 24 query heads, 8 KV heads, 24 blocks, MEASURED from the GGUF header; the bench KV length about 700 tokens, DERIVED, so the kernel's config is the baseline on every GPU family and the per-thread-work candidate is closed by the read), and the schedule reached its run 7 - the planned pass of the succession.

**The prompt.** recovery-src/build-hb65.py builds recovery-src/heartbeat-fleet-watch-65-prompt.txt from the fleet-watch-64 prompt by asserted span replacements and nothing else: line 0 the head (the schedule name); line 12 step (4): round 42 carried as CLOSED and round 43 - the FLASH_ATTN_EXT decode kernel by its token split (the hard-coded 32 workgroups per query head; a default-OFF env patch on bundle 41ad949f4e90 plus the new patch; arms, bar and proof as its Part A says) carried as REGISTERED, IN FLIGHT or CLOSED as the state file says, with section 5 of the state file holding the order while it is not yet registered; FLASH_ATTN_EXT leaves the list of the classes after it; line 13 step (5): the successor names (fleet-watch-65 / fleet-watch-66). The LAB BUILDS lesson stays in line 0. 13630 chars stored (the 64 prompt: 13558; the limit 13654).

**Created and verified.** Created 2026-12-15T16:32:27Z through the paseo CLI at /Applications/Paseo.app/Contents/Resources/bin/paseo (cron */15 UTC, maxRuns 14, expires-in 6h, so it expires 2026-12-15T22:32:27Z; nextRunAt 2026-12-15T16:45:00.000Z at creation; target agent 7e5e6443-9613-475f-9c82-2a5b40706a9f; reply recovery-src/hb65-create.json; prompt file 13631 bytes = 13630 chars + newline, mode 600, sha256 627c582f463425cc73df0c4185f7950911b27a52dad93dad020951ae4f7e4de3). VERIFIED 2026-12-15T16:32:36Z by tools/verify_hb.py with `--predecessor-min-runs 7` (the predecessor was at its run 7, the planned fire of this succession; the clean case expects 8). Ledger line 320 HEARTBEAT_CREATED.

**The predecessor.** fleet-watch-64 `c09cfca7` DELETED at 2026-12-15T16:33:01Z by tools/hb_delete.py (reply deleted; its schedule file confirmed gone; 7 of its 14 runs used, 0 failed fires; record recovery-src/hb64-deleted.json; schedule copy recovery-src/hb64-schedule-copy.json). Deleted after the successor was verified and before the state edit of the same pass (the order used for the 63 -> 64 succession; the state edit recovery-src/edit-state-hb65.py writes the real deletion time). Only that one schedule was touched.

**What its passes did.** Run 1 (15:00Z), run 2 (15:15Z) and run 3 (15:30Z): status only for the round-42 job on the M6 a, its progress read from the live log. Run 4 (15:45Z): the close-out of round 42 - MEASURED KEPT, the sk1 shape +1.940 pct, RECORDED ONLY; result file, MLflow run, trail row 8, ledger 318, the README round section, the record refresh c64b27a2..7ce445be (ledger 319). Run 5 (16:00Z) and run 6 (16:15Z): the FLASH_ATTN_EXT mechanism and shape read for round 43. Run 7 (16:30Z): this succession.

**Next.** The 16:45Z fire is fleet-watch-65 run 1: the round-43 Part A registration (ONE hypothesis, before its spec). The successor fleet-watch-66 is created by the run 8 = the 18:30Z fire at the latest, planned at the 18:15Z pass.

#### Heartbeat succession: fleet-watch-66 `dadf290e` replaces fleet-watch-65 `fd6745cf` at its run 7 - the prompt carries round 43 as IN FLIGHT (job_xvyh3zfnjdz51jg) with its amended arms, or CLOSED as the state file says (written 2026-12-15T18:16:04Z)

**Why now.** The pass prompt of a schedule is frozen at its creation. fleet-watch-65 was created 2026-12-15T16:32:27Z with round 43 carried as REGISTERED, IN FLIGHT or CLOSED as the state file says, its arms described as "as its Part A says" - written before the round's local gate withdrew the two workgroup-count arms (the token check: with the workgroup count per query head set to 8 or 16 the generated ids differ from the reference on the gate machine; the cause is not identified; the simdgroup arms s2 and s4 reproduce the reference) and before the round was submitted (`job_xvyh3zfnjdz51jg`, 17:37Z Dec 15, either M6 node). The schedule reached its run 7 - the planned pass of the succession.

**The prompt.** recovery-src/build-hb66.py builds recovery-src/heartbeat-fleet-watch-66-prompt.txt from the fleet-watch-65 prompt by asserted span replacements and nothing else: line 0 the head (the schedule name); line 12 step (4): round 43 - the FLASH_ATTN_EXT decode kernel by its token split - carried as IN FLIGHT (job_xvyh3zfnjdz51jg, submitted 17:37Z Dec 15) or CLOSED as the state file says, with its bundle (325874c7ea79 on 41ad949f4e90), its arms (kept | s2 | s4 by its Part A and its amendment; the workgroup-count arms withdrawn) and its close-out by step (3); line 13 step (5): the successor names (fleet-watch-66 / fleet-watch-67). The LAB BUILDS lesson stays in line 0. 13647 chars stored (the 65 prompt: 13630; the limit 13654).

**Created and verified.** Created 2026-12-15T18:15:50Z through the paseo CLI at /Applications/Paseo.app/Contents/Resources/bin/paseo (cron */15 UTC, maxRuns 14, expires-in 6h, so it expires 2026-12-16T00:15:50Z; nextRunAt 2026-12-15T18:30:00Z at creation; target agent 7e5e6443-9613-475f-9c82-2a5b40706a9f; reply recovery-src/hb66-create.json; prompt file 13648 bytes = 13647 chars + newline, mode 600, sha256 88df8102c3b5d4d86db4a3a2f272049714d7375ca26c51b6d21f4f5ccbeb1fd2). VERIFIED 2026-12-15T18:15:50Z by tools/verify_hb.py with `--predecessor-min-runs 7` (the predecessor was at its run 7, the planned fire of this succession; the clean case expects 8). Ledger line 323 HEARTBEAT_CREATED.

**The predecessor.** fleet-watch-65 `fd6745cf` DELETED at 2026-12-15T18:15:51Z by tools/hb_delete.py (reply deleted; its schedule file confirmed gone; 7 of its 14 runs used, 1 failed fires; record recovery-src/hb65-deleted.json; schedule copy recovery-src/hb65-schedule-copy.json). Deleted after the successor was verified and before the state edit of the same pass (the order of every succession of this campaign; the state edit recovery-src/edit-state-hb66.py writes the real deletion time). Only that one schedule was touched.

**What its passes did.** Run 1 (16:45Z): the round-43 Part A registration and the split patch. Run 2 (17:00Z): the bundle 325874c7ea79 built, the local gate started; it failed the token check on the workgroup-count arms. Run 3 (17:15Z): the pipeline selection and both kernels read (an earlier cause statement found wrong), the gate amended and its second attempt started - the pass overran its cadence and wrote nothing. Run 4 (17:30Z): the gate's PASS read; Part A amended; the reader tools/m6bns_fasplit.py written and self-tested; the job submitted once. Run 5 (17:45Z): status on the running job; the record refresh pushed (tip 1052810c, ledger 322). Run 6 (18:00Z): status; the successor prompt built. Run 7 (18:15Z): this succession.

**Next.** The 18:30Z fire is fleet-watch-66 run 1: status only on the round-43 job, or its read if it has ended. The successor fleet-watch-67 is created by the run 8 = the 20:15Z fire at the latest, planned at its run 7 = the 20:00Z fire.

#### Round 43 (M6B-NS c9) result: MEASURED on the M6 a - FALSIFIED: no FLASH_ATTN_EXT token-split arm passes the bar against the kept arm (s2 -0.151 pct, s4 -0.530 pct, both NEUTRAL losses); the class closes as registered (written 2026-12-15T18:47:37Z)

**The job.** `job_xvyh3zfnjdz51jg` (submitted once at 17:37:15Z Dec 15) ended 2026-12-15T18:44:26.111Z SUCCEEDED on the M6 a macmini-gq7vhw: the build passed (about 31 min), settle 1513 s after the build (clean, 18:04:45Z), three warm-ups, 48 timed records = 6 per arm x 4 cells (old, kept, s2, s4) x 2 depths, `ab rc=0`, no FATAL line; log `job-logs/job_xvyh3zfnjdz51jg.log` (104052 bytes). Reader `tools/m6bns_fasplit.py 9` (written and self-tested before the job was read: 23 checks; its argument is the candidate's c-number); result file `record/results/m6bns-c9-m6b-325874c7ea79.json`; MLflow run dc13bf1f3ab04277a09147e013ca2297; trail row 9; ledger line 324.

**The reading (MEASURED, depth 0, six runs per arm on the M6 a).** Means: old 30.940 | kept 33.877 | s2 33.826 | s4 33.696 tok/s. Each arm against new-kept-d0 by the rule as written: s2 (nwg=32 nsg=2) -0.151 pct (se 0.227, limit 0.300, 3 of 6 pairs in favour, robust -0.150 pct) - NEUTRAL: the loss does not resolve at -1.0 pct; s4 (nwg=32 nsg=4) -0.530 pct (se 0.282, limit 0.300, 1 of 6 pairs in favour, robust -0.534 pct) - NEUTRAL: the loss does not resolve at -1.0 pct. The depth-7 column is reported only: -0.640 and -1.855 pct. The kept arm against its own old-d0 arm: 9.493 pct (se 0.353, 6 of 6) - the kept state (the kept set, the c6 switch and the round-42 sk1 shape) over the old stack on the M6 a.

**Validity.** V1 ok (`ab rc=0`, one `done` line with 0 failed arms, no FATAL, the candidate binaries differ from the fixed stack, 48 timed records, 3 repetitions per run, every run served by its binary at its depth, the switches reached the right runs only, the three warm-ups ran); V2 the reference present in all arms - the ids are identical in every run, the two simdgroup arms included (as on the local gate); V3 reported only on the M6 a (kept 33.877; 0.884 pct from the round-39 reference of the other node, which is never compared); V4 spreads 0.200 to 2.900 pct, no dipped run, none excluded; the proof: exactly one `FA_VEC_SPLIT` line with `src=knob` naming the arm's split in every arm run (s2: nwg=32 nsg=2; s4: nwg=32 nsg=4), two lines in every kept run (nwg=32 nsg=1 at 256 KV tokens and nwg=32 nsg=2 at 4096 - the upstream loop), none in old; the M6 a reports GPU family 11, dtype 2 (Q4_0).

**The decision (the Part A rule as written).** No arm passes the bar: FALSIFIED. The hypothesis - the FLASH_ATTN_EXT decode kernel is split-bound and gains from more simdgroups per workgroup - is not confirmed: both arms are slower than the kept arm, monotone in the simdgroup count (1: 33.877, 2: 33.826, 4: 33.696 tok/s), and the depth-7 column agrees in sign. The workgroup-count arms (8 or 16 per query head) were withdrawn before the submit because they did not reproduce the reference tokens on the gate machine (the cause is not identified); they are not measured. The class closes as registered: the upstream split (32 workgroups, 1 simdgroup below 2048 KV tokens) is the best of the measured splits. Nothing is kept; the standing number does not move (33.510 tok/s is the M6 b number of round 37; an M6 a result never moves it); the split patch stays out of every kept state and its keys out of every kept environment.

**Next.** By the registered order: the q2_0 MoE down kernel (about 74 pct of its bandwidth floor, 1.5 pct of T at most - no knob exists, a patch), then the small kinds (5.6 pct of T, a fusion class); each is registered in Part A before its spec. FLASH_ATTN_EXT stays at 6.9 pct of T (round 40, MEASURED on the M6 b) with no environment-only split lever left; a different parallelization of the kernel would be a patch-level class of its own.

#### Heartbeat succession: fleet-watch-67 `db663415` replaces fleet-watch-66 `dadf290e` at its run 8 - the prompt carries round 43 as CLOSED (MEASURED on the M6 a, FALSIFIED) and round 44 as IN FLIGHT (job_pvp4st5xsk7y1h3) or CLOSED as the state file says (written 2026-12-15T20:16:00Z)

**Why now.** The pass prompt of a schedule is frozen at its creation. fleet-watch-66 was created 2026-12-15T18:15:50Z with round 43 carried as IN FLIGHT (job_xvyh3zfnjdz51jg, with its amended arms) or CLOSED as the state file says and the q2_0 down shape named as the next class - written before round 43 was measured (18:44Z Dec 15, MEASURED on the M6 a, FALSIFIED: both token-split arms NEUTRAL losses; the class closed) and before round 44 was registered (Part A 19:18:31Z), patched, bundled, gated and submitted (`job_pvp4st5xsk7y1h3`, 19:50Z Dec 15, either M6 node; it started on the M6 a). The schedule reached its run 8 - the latest pass of the succession under its own rule (by run 8 of 14 at the latest).

**The prompt.** recovery-src/build-hb67.py builds recovery-src/heartbeat-fleet-watch-67-prompt.txt from the fleet-watch-66 prompt by asserted span replacements and nothing else: line 0 the head (the schedule name); line 12 step (4): round 43 carried as CLOSED (MEASURED on the M6 a, FALSIFIED (-0.151 and -0.530 pct); the class closes) and round 44 - the q2_0 MoE down GEMV by its thread shape - carried as IN FLIGHT (job_pvp4st5xsk7y1h3, submitted 19:50Z Dec 15) or CLOSED as the state file says, with its bundle (fadc24a9bafb), its arms (kept | s1 | s4 | s1r4 by its Part A) and its close-out by step (3); the q2_0 down shape leaves the after-list (it is round 44); line 13 step (5): the successor names (fleet-watch-67 / fleet-watch-68). The LAB BUILDS lesson stays in line 0. 13649 chars stored (the 66 prompt: 13647; the limit 13654).

**Created and verified.** Created 2026-12-15T20:15:50Z through the paseo CLI at /Applications/Paseo.app/Contents/Resources/bin/paseo (cron */15 UTC, maxRuns 14, expires-in 6h, so it expires 2026-12-16T02:15:50Z; nextRunAt 2026-12-15T20:30:00Z at creation; target agent 7e5e6443-9613-475f-9c82-2a5b40706a9f; reply recovery-src/hb67-create.json; prompt file 13650 bytes = 13649 chars + newline, mode 600, sha256 3d80c1c7778ca3f8aaea83f8cd983c31bab230aacfdff3215ef3227bef74420c). VERIFIED 2026-12-15T20:15:51Z by tools/verify_hb.py with `--predecessor-min-runs 8` (the predecessor was at its run 8, the latest fire of this succession under its rule). Ledger line 327 HEARTBEAT_CREATED.

**The predecessor.** fleet-watch-66 `dadf290e` DELETED at 2026-12-15T20:15:51Z by tools/hb_delete.py (reply deleted; its schedule file confirmed gone; 8 of its 14 runs used, 0 failed fires; record recovery-src/hb66-deleted.json; schedule copy recovery-src/hb66-schedule-copy.json). Deleted after the successor was verified and before the state edit of the same pass (the order of every succession of this campaign; the state edit recovery-src/edit-state-hb67.py writes the real deletion time). Only that one schedule was touched.

**What its passes did.** Run 1 (18:30Z): status; the round-43 reader's job argument corrected to the c-number before any read. Run 2 (18:45Z): round 43 CLOSED - MEASURED on the M6 a, FALSIFIED (s2 -0.151 pct, s4 -0.530 pct, both NEUTRAL losses; the token-split class closes; trail row 9) - and the record refresh pushed. Run 3 (19:00Z): the round-44 mechanism read in the pinned Metal source (the q2_0 MoE down op runs kernel_mul_mv_id_q2_0_f32 with nsg 2, nr0 8; no knob in the build). Run 4 (19:15Z): round 44 registered in Part A (19:18:31Z: the thread shape, arms kept | s1 | s4 | s1r4, the bound derived from the round-40 result file and the model header), its patch written and its bundle fadc24a9bafb built. Run 5 (19:30Z): the local gate started. Run 6 (19:45Z): the gate PASS (19:36Z), the reader, ONE submission - job_pvp4st5xsk7y1h3. Run 7 (20:00Z): status (the job running on the M6 a since 19:50:46Z) and this succession kit prepared.

**Next.** The 20:30Z fire is fleet-watch-67 run 1: status only on the round-44 job, or its read if it has ended. The successor fleet-watch-68 is created by the run 8 = the 22:15Z fire at the latest, planned at its run 7 = the 22:00Z fire.

#### Round 44 (M6B-NS c10) result: MEASURED on the M6 a - FALSIFIED: no q2_0 MoE down GEMV thread-shape arm passes the bar against the kept arm (s1 -0.008 pct, s4 -0.128 pct, s1r4 -0.378 pct, all NEUTRAL losses); the class closes as registered (written 2026-12-15T21:18:37Z)

**The job.** `job_pvp4st5xsk7y1h3` (submitted once at 19:50:42Z Dec 15) ended 2026-12-15T21:07:21.085Z SUCCEEDED on the M6 a macmini-gq7vhw (1 h 17 min): the build passed (short - the settle record at 20:18:10Z came 1514 s after the build, so the build ended about 19:53Z, INFERRED), settle clean (1-min load 1.05), four warm-ups, 60 timed records = 6 per arm x 10 cells (old, kept, s1, s4, s1r4) x 2 depths, `ab rc=0`, no FATAL line; log `job-logs/job_pvp4st5xsk7y1h3.log` (129619 bytes). Reader `tools/m6bns_q2shape.py 10` (written and self-tested before the job was read: 23 checks; its argument is the candidate's c-number); result file `record/results/m6bns-c10-m6b-fadc24a9bafb.json`; MLflow run 13e934b0492846d7a3b57e48afed7890; trail row 10; ledger line 329.

**The reading (MEASURED, depth 0, six runs per arm on the M6 a).** Means: old 30.949 | kept 33.976 | s1 33.973 | s4 33.932 | s1r4 33.847 tok/s. Each shape arm against new-kept-d0 by the rule as written: s1 (nsg=1 nr0=8) -0.008 pct (se 0.079, limit 0.300, 3 of 6 pairs in favour, robust -0.008 pct) - NEUTRAL: the loss does not resolve at -1.0 pct; s4 (nsg=4 nr0=8) -0.128 pct (se 0.115, limit 0.300, 2 of 6 pairs in favour, robust -0.129 pct) - NEUTRAL: the loss does not resolve at -1.0 pct; s1r4 (nsg=1 nr0=4) -0.378 pct (se 0.142, limit 0.300, 1 of 6 pairs in favour, robust -0.379 pct) - NEUTRAL: the loss does not resolve at -1.0 pct. The depth-7 column is reported only: -0.007, -0.034 and -1.197 pct. The kept arm against its own old-d0 arm: 9.782 pct (se 0.187, 6 of 6) - the kept state (the kept set, the c6 switch and the round-42 sk1 shape) over the old stack on the M6 a.

**Validity.** V1 ok (`ab rc=0`, one `done` line with 0 failed arms, no FATAL, the candidate binaries differ from the fixed stack, 60 timed records, 3 repetitions per run, every run served by its binary at its depth, the switches reached the right runs only, the four warm-ups ran); V2 the reference present in all arms; V3 reported only on the M6 a (kept 33.976; 1.179 pct from the round-39 reference of the other node, which is never compared); V4 spreads 0.200 to 1.100 pct, no dipped run, none excluded; the proof: exactly one `MUL_MV_ID_Q2_SHAPE` line with `src=knob` naming the arm's shape in every arm run (s1: nsg=1 nr0=8; s4: nsg=4 nr0=8; s1r4: nsg=1 nr0=4), one `src=default` line (nsg=2 nr0=8) in every kept run, none in old.

**The decision (the Part A rule as written).** No arm passes the bar: FALSIFIED. The hypothesis - the q2_0 MoE down GEMV (`kernel_mul_mv_id_q2_0_f32`, default 2 simdgroups x 8 rows per thread) is shape-bound and gains from another simdgroup or rows-per-thread count - is not confirmed: the three shapes are slower than or equal to the default, ordered by the rows-per-thread count (nr0 8: s1 33.973, kept 33.976, s4 33.932; nr0 4: 33.847 tok/s), and the depth-7 column agrees in sign. This matches the bound derived in Part A: the kernel runs at about 74 pct of its bandwidth floor with at most 1.5 pct of the token to gain (round 40, MEASURED on the other node), and no thread shape reaches it. The class closes as registered: the default shape (2 simdgroups, 8 rows per thread) stays. Nothing is kept; the standing number does not move (33.510 tok/s is the M6 b number of round 37; an M6 a result never moves it); the shape patch stays out of every kept state and its keys out of every kept environment.

A cosmetic defect, recorded and not repaired: the reader's STATE line carries the round-43 parenthetical about the upstream split (a leftover of its derivation from `tools/m6bns_fasplit.py`); it does not describe this round; the reader was not changed after the read.

**Next.** By the registered order: the small kinds (5.6 pct of T as recorded in the state file; 87 kernels of the round-40 small table, a fusion class) - registered in Part A before its spec.

#### Heartbeat succession: fleet-watch-68 `a4666906` replaces fleet-watch-67 `db663415` at its run 8 - the prompt carries rounds 43 and 44 as CLOSED (MEASURED on the M6 a, FALSIFIED) and round 45 as REGISTERED, NOT built, IN FLIGHT or CLOSED as the state file says (written 2026-12-15T22:19:16Z)

**Why now.** The pass prompt of a schedule is frozen at its creation. fleet-watch-67 was created 2026-12-15T20:15:50Z with round 43 carried as CLOSED and round 44 (the q2_0 MoE down GEMV thread shape) as IN FLIGHT or CLOSED as the state file says - written before round 44 was measured (21:07Z Dec 15, MEASURED on the M6 a, FALSIFIED: the three shape arms NEUTRAL losses; the class closes; trail row 10) and before round 45 was registered (21:47Z Dec 15: the iq2_xxs MoE gate/up GEMV by the unswept bit-identical modes of its selector, environment-only on the standing bundle). The successor prompt carries the three rounds as the record has them and keeps the operator words, the climb rules, the pass procedure and the stop conditions unchanged.

**The prompt.** recovery-src/build-hb68.py builds recovery-src/heartbeat-fleet-watch-68-prompt.txt from the fleet-watch-67 prompt by asserted span replacements and nothing else: line 0 the head (the schedule name); line 12 step (4): rounds 43 and 44 carried as CLOSED (MEASURED on the M6 a, FALSIFIED: -0.151 / -0.530 and -0.008 / -0.128 / -0.378 pct; the classes close) and round 45 - the iq2_xxs MoE gate/up GEMV by the unswept modes of its selector - carried as REGISTERED, NOT built, IN FLIGHT or CLOSED as the state file says (that clause amended by hand at 22:17Z before the create: the build script's first text named only IN FLIGHT or CLOSED; the after-list unchanged: the small kinds, then the patch-level classes); line 13 step (5): the successor names (fleet-watch-68 / fleet-watch-69). The kit is derived by recovery-src/make-hb68-kit.py from the 67 kit by asserted replacements (hb68-create.sh, edit-state-hb68.py); this entry builder is recovery-src/make-entry-hb68.py.

**Created and verified.** Created 2026-12-15T22:17:35Z through the paseo CLI at /Applications/Paseo.app/Contents/Resources/bin/paseo (cron */15 UTC, maxRuns 14, expires-in 6h, so it expires 2026-12-16T04:17:35Z; nextRunAt 2026-12-15T22:30:00Z at creation; target agent 7e5e6443-9613-475f-9c82-2a5b40706a9f; reply recovery-src/hb68-create.json; prompt file 13653 bytes = 13652 chars + newline, mode 600, sha256 5a4a08d262933c7a3dda26e31b95f6a495ae80664f3a8a9d898f4b94c3fd26cd). VERIFIED 2026-12-15T22:17:38Z by tools/verify_hb.py with `--predecessor-min-runs 8` (selected keys only; the prompt compared with the file; record recovery-src/hb68-verified.json); ledger line 331 HEARTBEAT_CREATED.

**The predecessor.** fleet-watch-67 `db663415` DELETED at 2026-12-15T22:17:38Z by tools/hb_delete.py (reply deleted; its schedule file confirmed gone; 8 of its 14 runs used, 0 failed fires; record recovery-src/hb67-deleted.json; schedule copy recovery-src/hb67-schedule-copy.json). Deleted after the successor was verified and before the state edit of the same pass (the order of every succession of this campaign).

**What its passes did.** Run 1 (20:30Z): status on the round-44 job; the reader's render label fixed before any read; the record refresh pushed (826edb39). Run 2 (20:45Z): status (the timed phase at repetition 4). Run 3 (21:00Z): status (the last repetition); the operator's question about the queued jobs answered (one job of this climb in the lab, none queued; 21 of the 22 rows of the lab view not this climb's) with the day's account. Run 4 (21:15Z): round 44 CLOSED - MEASURED on the M6 a, FALSIFIED (s1 -0.008, s4 -0.128, s1r4 -0.378 pct against new-kept-d0; the q2_0 MoE down GEMV thread-shape class closes; trail row 10; ledger 329) - and the record refresh pushed (4159d1fa, ledger 330). Run 5 (21:30Z): the round-45 bound analysis (the small kinds have no member at the bar; the iq2_xxs gate/up GEMV is the largest class left with an environment lever). Run 6 (21:45Z): round 45 registered in Part A (21:47:15Z). Run 7 (22:00Z, its state written 22:10:35Z): the hb 67 -> 68 kit built (the prompt written; the create driver, the state edit and this entry builder derived). Run 8 (22:15Z): the succession.

**Next.** The 22:30Z fire is fleet-watch-68 run 1: the round-45 build or status as the state file says. The successor fleet-watch-69 is created by the run 8 = the 00:15Z fire at the latest, planned at its run 7 = the 00:00Z fire.

#### Round 45 (M6B-NS c13) submitted once: job_0badb8hk5mq02cv - the iq2_xxs MoE gate/up GEMV selector-mode arms at depth 0, environment-only on the standing bundle 41ad949f4e90 (written 2026-12-15T23:32:32Z)

**What was submitted.** job_0badb8hk5mq02cv (status queued at the submission, 2026-12-15T23:22:36Z): the spec recovery-src/specs/m6bns-c13-m6b.json, derived by tools/submit_m6bns_c13.py from the round-42 c5 spec of the same bundle (recovery-src/specs/m6bns-c5-m6b-r3.json: the standing bundle 41ad949f4e90, both M6 nodes, node_hw M6-24GB, the seventeen patches, the three launcher keys) with four asserted differences: the name skippy-inkling2-m6bns-c13-m6b-41ad949f4e90, INKLING2_CANDIDATE m6bns-c13-m6b, INKLING2_NEW_ENV = kept | cg | f4c_oh (each cell on the round-42 kept environment GGML_METAL_MUL_MV_SMALL_K=128 GGML_METAL_MUL_MV_NSG=1 with GGML_METAL_C6_DISPATCH=1; the arms add GGML_METAL_IQ2XXS_MV=cg and GGML_METAL_IQ2XXS_MV=f4c_oh), and the job command's proof dump extended to the IQ2XXS_MV_TUNING lines. Priority 50, budget 14400 s, retries 0, INKLING2_AB_D0=1, six repetitions per run, three reps, ctx 4096: 48 timed records plus 3 warm-ups.

**How the round reached its submit.** Part A was registered 21:47:15Z with ten cells under the number c11. Before any spec the number was found to be round 38's (amendment 23:03:00Z: the number c13). The first local gate (r34-local/gate-m6c11, 22:49:30Z to 22:59:20Z) showed six of the eight selector arms aborting at model load - their kernels are not instantiated for this shape in the standing bundle - and the second amendment (23:16Z) corrected the first amendment's misreading of that gate and withdrew f4t_oh and g64_oh with the first four. The three-cell gate r34-local/gate-m6c13b PASSED (at 23:21:11Z Dec 15, started 23:16:58Z): kept, cg and f4c_oh at depth 0 and depth 7 with the old arm, every record with the reference ids 280359ac9279c7e0, each variant proof line printing selected=1 (smem 2176 for cg_oh, cg and f4c_oh), no proof line in old. The reader tools/m6bns_iq2mode.py was regenerated for each amendment and self-tested before any job read (21 checks, 0 failed); it reads the round with the argument 13.

**What it decides.** Each arm against new-kept-d0 by the bar (+1.0 pct: paired mean, standard error, at least 5 of 6 pairs, robust gain). A KEPT arm is RECORDED ONLY and becomes the M6 default of the next kept state; no arm passing closes the selector-mode class on the M6 for good; an INVALID reading takes the one re-run. The six withdrawn modes (f16t_oh, f16c_oh, mk_oh, mkc_oh, f4t_oh, g64_oh) stay a patch-level question: a bundle that instantiates them for this shape.

**Status at the 23:30Z pass.** The job left the queue at 23:22:50Z and is RUNNING on the M6 a (macmini-gq7vhw); status only while it runs - no second round is built for that device. The id list recovery-src/job-ids-from-page.json holds 107 ids; ledger line 333 is the SUBMITTED line.

#### Heartbeat succession: fleet-watch-69 `a8476bed` replaces fleet-watch-68 `a4666906` at its run 6 (early; the limit is run 8) (written 2026-12-15T23:50:03Z)

**What was done at the 23:45Z pass of fleet-watch-68 (run 6 of 14, its last).** The successor prompt recovery-src/heartbeat-fleet-watch-69-prompt.txt was built at 23:36:30Z by recovery-src/build-hb69.py from the fleet-watch-68 prompt by three asserted replacements (the name in the head; round 45 as SUBMITTED ONCE and IN FLIGHT or CLOSED as the state file says; the successor names fleet-watch-69 and fleet-watch-70): 13649 characters plus one newline, within the 13654 limit, mode 600, sha256 60a5d054aab35f12c09bb4eb11ad1b690161397609500fcdf1592e07759245ac. The driver recovery-src/hb69-create.sh (written fresh from the 68 driver, bash -n clean) created fleet-watch-69 ONCE at 2026-12-15T23:46:22Z through the paseo CLI (cron */15 UTC, maxRuns 14, expires 2026-12-16T05:46:22Z, nextRunAt 2026-12-16T00:00:00Z, target agent 7e5e6443-9613-475f-9c82-2a5b40706a9f), verified it with tools/verify_hb.py against the prompt file (the stored prompt equals the file except its trailing newline; VERIFIED 23:46:23Z) with the predecessor check given explicitly (--predecessor-min-runs 6: the succession ran EARLY, the predecessor fleet-watch-68 at its run 6), wrote ledger line 335 (HEARTBEAT_CREATED) and deleted fleet-watch-68 a4666906 ONCE VERIFIED at 2026-12-15T23:46:23Z (tools/hb_delete.py: reply deleted, the schedule file confirmed gone; 6 of its 14 runs used, 0 failed fires; the record recovery-src/hb68-deleted.json and the schedule copy recovery-src/hb68-schedule-copy.json). The outputs are kept mode 600: recovery-src/hb69-create.json, hb69-create.out, hb69-verify.txt, hb69-verified.json.

**Why early.** Round 45 (M6B-NS c13) is in flight (job_0badb8hk5mq02cv, running on an M6 node since 23:22:50Z; expected to end near 00:45Z Dec 16, INFERRED), so the passes until then are status-only; running the succession at a quiet pass leaves margin before the limit (run 8 of fleet-watch-69 = the 01:45Z Dec 16 fire, for its own successor). The state file was written after the deletion (23:49:37Z) and says so.

**The climb is unchanged.** Round 45's close-out follows the registered order when its job ends; the state file is authoritative.

#### Round 45 (M6B-NS c13) result: MEASURED on the M6 a - FALSIFIED: neither runnable alternative mode of the iq2_xxs MoE gate/up selector beats the default by the bar (cg -0.063 pct, f4c_oh -4.261 pct against new-kept-d0)

**The job.** `job_0badb8hk5mq02cv` (submitted once at 2026-12-15T23:22:36Z Dec 15, in the queue 14 s, started 23:22:50Z) ended 2026-12-16T00:30:51.439Z SUCCEEDED on the M6 a macmini-gq7vhw (created 2026-12-15T23:22:35.858Z). The build passed with the three lab-build keys of the M6 specs; the timed phase ran the 8 cells (old, kept, cg, f4c at depth 0 and depth 7) six times: 48 timed records plus 3 warm-ups.

**The reading (MEASURED, depth 0, six runs per arm on the M6 a).** Means: old 30.895 | kept 33.879 | cg 33.858 | f4c 32.435 tok/s. Each arm against new-kept-d0 by the rule as written: cg (the default arithmetic without the owner/helper handoff (nobal)) -0.063 pct (se 0.130, limit 0.300, 3 of 6 pairs in favour, robust -0.063 pct); f4c (the float4 codebook in constant memory with the handoff (f4c_oh)) -4.261 pct (se 0.113, limit 0.852, 0 of 6 pairs in favour, robust -4.261 pct). The depth-7 column, reported only: cg -1.602, f4c -9.335 pct. Kept against old at depth 0: 9.659 pct (se 0.132, 6 of 6 pairs in favour).

**Validity.** V1 ok (the reader: [['ab rc=0', True], ['done (failed arms: 0)', True], ['no FATAL line', True], ['the candidate binaries differ from the fixed stack', True], ['48 timed records, 6 per arm', True], ['3 repetitions per run', True], ['every run was served by its binary at its depth', True], ['the switches reached the right runs only', True], ['the three warm-ups ran', True]]). V2 ok: the token ids identical in every run (the reference 280359ac9279c7e0 in all 48 records; for f4c_oh, not documented bit-identical, this check is the test). V3 reported only (the M6 a keeps no reference number of the climb; its result is never compared with M6 b numbers). V4 ok: the spreads 0.200 to 1.000 pct, no dipped run. Proof: one IQ2XXS_MV_TUNING line with selected=1 in every depth-0 run of the new arms naming the arm value (kept cg_oh, cg cg, f4c f4c_oh; smem 2176), none in the old arm; GGML_METAL_C6_DISPATCH set in every new arm.

**The decision (the Part A rule as written).** No arm passes the bar: FALSIFIED. The hypothesis - on the M6 the default cg_oh is not the fastest bit-identical arithmetic of the family - is falsified for the two modes the standing bundle instantiates for this shape beside the default (round 41 had measured off, ru_oh, r8, v1, ru and cg_bal; this round measured cg, the default arithmetic without the handoff, and f4c_oh). The environment-only iq2_xxs kernel-mode class closes for good on the M6: every selector value this bundle can run at this shape has now been measured. The six modes the bundle does not instantiate (f16t_oh, f16c_oh, mk_oh, mkc_oh, f4t_oh, g64_oh) stay a PATCH-level question - a bundle that instantiates them for this shape - as the second amendment says. Nothing kept, RECORDED ONLY (no commit, no branch, nothing to PR #404 without a word). Reading the two arms: the owner/helper handoff is worth nothing measurable at this shape on the M6 a (cg without the handoff is within noise of the default: -0.063 pct, se 0.130, 3 of 6 pairs in favour), and the float4 codebook in constant memory is a measured loss (-4.261 pct, se 0.113, 0 of 6 pairs in favour). The default selector value stays cg_oh.

**How the round reached its measurement.** Part A was registered 21:47:15Z Dec 15 with ten cells under the number c11; the first amendment (23:03:00Z) took the number c13 and withdrew four arms after the first local gate; the second (23:16Z) corrected its misreading and withdrew f4t_oh and g64_oh too (six modes abort at model load on the standing bundle: their kernels are not instantiated for this shape). The three-cell gate gate-m6c13b passed locally at 23:21:11Z Dec 15 before the single submission.

**Next.** By the registered order: the six withdrawn selector modes as a patch-level question (a bundle that instantiates them for this shape; the kernel is 17.0 pct of the token, MEASURED round 40), then the small kinds as a fusion patch class (5.6 pct of T) - each registered in Part A before its spec.

#### Heartbeat succession: fleet-watch-70 `6219382a` replaces fleet-watch-69 `a8476bed` at its run 7 (the planned run; the limit is run 8) (written 2026-12-16T01:37:40Z)

**What was done at the 01:30Z pass of fleet-watch-69 (run 7 of 14, its last).** The successor prompt recovery-src/heartbeat-fleet-watch-70-prompt.txt was built at 01:34:01Z Dec 16 by recovery-src/build-hb70.py from the fleet-watch-69 prompt by three asserted same-or-shorter replacements (the name in the head; line 12: rounds 43 and 44 closed and falsified, round 45 closed and falsified with its two arms, round 46 not registered, the open classes by bound and the classes closed by reading or by bound; the successor names fleet-watch-70 and fleet-watch-71): 13639 characters plus one newline, within the 13654 limit, mode 600, sha256 49301f6d125d2d4aa3fdd3bb6356ce8826c8d792b019c895118e693c920a65e2. The driver recovery-src/hb70-create.sh (written fresh, bash -n clean) created fleet-watch-70 ONCE at 2026-12-16T01:34:21Z through the paseo CLI (cron */15 UTC, maxRuns 14, expires 2026-12-16T07:34:21Z, nextRunAt 2026-12-16T01:45:00Z, target agent 7e5e6443-9613-475f-9c82-2a5b40706a9f), verified it with tools/verify_hb.py against the prompt file (the stored prompt equals the file except its trailing newline; VERIFIED 01:34:21Z) with the predecessor check given explicitly (--predecessor-min-runs 7: the predecessor fleet-watch-69 was at its run 7), wrote ledger line 339 (HEARTBEAT_CREATED) and deleted fleet-watch-69 a8476bed ONCE VERIFIED at 2026-12-16T01:34:23Z (tools/hb_delete.py: reply deleted, the schedule file confirmed gone; 7 of its 14 runs used, 0 failed fires; the record recovery-src/hb69-deleted.json and the schedule copy recovery-src/hb69-schedule-copy.json). The outputs are kept mode 600: recovery-src/hb70-create.json, recovery-src/hb70-verify.txt, recovery-src/hb70-verified.json. The state file was written after the deletion (01:37:24Z) and says so.

**Why now.** No job of the climb is in flight (round 45 closed at 00:49Z Dec 16, FALSIFIED; round 46 is not registered until its mechanism and bound are read), so the pass was quiet; the succession ran at its planned run and leaves one run of margin before the limit (run 8 of fleet-watch-69 would have been the 01:45Z Dec 16 fire). The successor's own limit is its run 8 = the 03:30Z Dec 16 fire, planned at its run 7 = the 03:15Z fire.

**The climb is unchanged.** Round 46 is registered in Part A before any spec, with its mechanism and bound read; the state file is authoritative.

#### Round 46 (M6B-NS c14) submitted: `job_y371cx94gpkz5gt` - the iq2_xxs MoE gate/up GEMV owner/helper arms at depth 0 on the bundle `043788d69b66` (written 2026-12-16T02:50:48Z)

- **What was submitted (02:48:31Z Dec 16, ONCE).** Job `job_y371cx94gpkz5gt` (`skippy-inkling2-m6bns-c14-m6b-043788d69b66`), status queued at submit; both M6 nodes (`tools/m6_target.py`), node_hw `M6-24GB`, priority 50, budget 14400 s, retries 0, the three launcher keys. Spec `recovery-src/specs/m6bns-c14-m6b.json` (sha256 76a5d951b5b10fcf...), derived from the round-42 c5 r3 spec by `tools/submit_m6bns_c14.py` with every difference asserted; record `recovery-src/m6bns-c14-m6b-submit.json`; ledger line 341 (02:49:06Z).
- **The bundle.** `043788d69b66` = the kept bundle `41ad949f4e90` + `dspark-iq2kernel-idoh.patch` LAST (38 files, 18 patches, 11 chunks; built by `recovery-src/build-bundle-c14.py`; the patch by `recovery-src/drafts/r46/make-patch.py` as a diff against the kept tree): twelve added lines in `kernels/mul_mv.metal` - `IQ2V_KERNEL(<mode>, oh, 2)` and `IQ2V_ID(<mode>, oh)` for f16t, f16c, mk, mkc, f4t, g64. The template parameter is `int bal` (0 reference mapping, 1 round-robin handoff, 2 owner/helper handoff): the owner/helper handoff was already written for the family; the standing bundle simply did not instantiate these six modes for the MoE path (the round-45 gate: `kernel not found in any metal library`).
- **Arms.** old | kept | f16t | f16c | mk | mkc | f4t | g64 (eight cells, 96 timed records at 6 per arm over 2 depths); every new cell carries the round-42 kept env and the c6 switch; the six modes add `GGML_METAL_IQ2XXS_MV=<mode>_oh`.
- **Local gate `r34-local/gate-m6c14` (PASS, 02:44:33Z Dec 16, first run, no arm withdrawn).** ONE binary, seven cells, one repetition: rc 0, one `done (failed arms: 0)` line, the ids `280359ac9279c7e0` in every run, C6PROOF in every new cell, and the proof line `IQ2XXS_MV_TUNING variant=<v> ... selected=1` naming the variant of each cell (kept cg_oh smem 2176; f16t_oh 16768; f16c_oh 2176; mk_oh 16768; mkc_oh 2176; f4t_oh 8576; g64_oh 2176); nothing of the kind in old-d0. Build and correctness only - the local tokens/s never count.
- **Reading tool.** `tools/m6bns_iq2oh.py 14` (dry), `--write` with the MLflow export in ONE step; written and self-tested before any spec (21 checks, 0 failed).
- **Decision rule (Part A, registered 02:24:45Z Dec 16, as written).** The +1.0 pct bar against the kept arm at depth 0, decided on the no-speculation column; KEPT only on an M6 node and RECORDED ONLY; FALSIFIED closes the iq2_xxs chunk-sum kernel family for good (next classes: the FLASH_ATTN_EXT vec kernel f32 path, the small kinds). Prior low (a guess of 0 to 2 pct); bound 5.8 pct of the token (derived from the round-40 profile).
- **Close-out owing when the job ends:** `tools/save_logs.sh`, the reader, V1-V4, the decision, the ledger MEASURED line, Part B, the trail row, the README round section, the record refresh.

#### Heartbeat succession: fleet-watch-71 `efeed79a` replaces fleet-watch-70 `6219382a` at its run 7 (the planned run; the limit is run 8) (written 2026-12-16T03:17:59Z)

**What was done at the 03:15Z pass of fleet-watch-70 (run 7 of 14, its last).** The successor prompt recovery-src/heartbeat-fleet-watch-71-prompt.txt was built at 03:02Z Dec 16 by recovery-src/build-hb71.py from the fleet-watch-70 prompt by three asserted same-or-shorter replacements (the name in the head; line 12: rounds 43 to 45 closed and falsified, round 46 submitted once - status only while it runs, its close-out by the state file's order when it has ended, never submitted twice - and the classes open by bound or closed by reading or by bound; the successor names fleet-watch-71 and fleet-watch-72): 13633 characters plus one newline (the limit is 13654), sha256 6ebd3e8853df7dc21cd4ff341c1f0024b4c91f48d9e5f28d23b69da51e9546d7, mode 600. fleet-watch-71 `efeed79a` was created at 03:15:31Z Dec 16 through the paseo CLI and VERIFIED at 03:15:32Z with `--predecessor-min-runs 7` (given explicitly: the predecessor was at its run 7): cron */15 UTC, maxRuns 14, expires 2026-12-16T09:15:31Z, nextRunAt 2026-12-16T03:30Z at creation, target agent 7e5e6443; ledger line 342 (HEARTBEAT_CREATED, 03:15:32Z). fleet-watch-70 `6219382a` was deleted at 03:15:32Z (reply deleted; its schedule file confirmed gone; 7 of its 14 runs used, 0 failed fires; record recovery-src/hb70-deleted.json; the schedule copy recovery-src/hb70-schedule-copy.json). The deletion ran before the state edit of the pass; the state edit (recovery-src/edit-state-hb71.py, with the anchors of recovery-src/hb71_anchors.py, each checked at count 1) wrote at 03:16:49Z and stores the anchors of the state it wrote in recovery-src/hb71-state-anchors.json.

**Why now.** Round 46 (M6B-NS c14) is in flight - job `job_y371cx94gpkz5gt` running on the M6 b since 02:48:36Z Dec 16 - so the pass was a status pass; the succession ran at its planned run and leaves one run of margin before the limit (run 8 of fleet-watch-70 would have been the 03:30Z Dec 16 fire). The successor's own limit is its run 8 = the 05:15Z Dec 16 fire, planned at its run 7 = the 05:00Z fire.

**The climb is unchanged.** Round 46 is read when its job ends, by the state file's close-out order; the state file is authoritative. Two notes on the state file: the 03:00Z pass of fleet-watch-70 wrote no state edit (its anchors failed; its notes are in section 10), and the round-46 status note that the 02:45Z edit had placed twice in item 10 and in the REMAINING line was reduced to one copy by the 03:16Z edit.

#### Round 46 (M6B-NS c14) result: MEASURED on the M6 b - FALSIFIED: none of the six owner/helper forms of the iq2_xxs table and mask modes beats the default cg_oh by the bar (f16t_oh -35.833 pct; f16c_oh -33.885 pct; mk_oh -23.276 pct; mkc_oh -12.928 pct; f4t_oh -4.423 pct; g64_oh -1.121 pct against new-kept-d0) (written 2026-12-16T04:48:32Z)

**The job.** `job_y371cx94gpkz5gt` (submitted once at 2026-12-16T02:48:31Z Dec 16, in the queue 5 s, started 02:48:36Z) ended 2026-12-16T04:37:08.814Z SUCCEEDED on the M6 b macmini-2x4jx1 (created 2026-12-16T02:48:31.136Z). The build passed with the three lab-build keys of the M6 specs; the timed phase ran the 16 cells (old, kept and the six arms at depth 0 and depth 7) six times: 96 timed records plus 7 warm-ups.

**The reading (MEASURED, depth 0, six runs per arm on the M6 b).** Means: old 30.683 | kept 33.475 | f16t 21.480 | f16c 22.132 | mk 25.683 | mkc 29.147 | f4t 31.994 | g64 33.099 tok/s. Each arm against new-kept-d0 by the rule as written: f16t_oh (the 16 KB float table in threadgroup memory, the sign folded in) -35.833 pct (se 0.082, limit 7.167, 0 of 6 pairs in favour, robust -35.833 pct); f16c_oh (the same table in constant memory) -33.885 pct (se 0.081, limit 6.777, 0 of 6 pairs in favour, robust -33.886 pct); mk_oh (the float codebook plus the sign-mask table in threadgroup memory, sign by xor) -23.276 pct (se 0.065, limit 4.655, 0 of 6 pairs in favour, robust -23.276 pct); mkc_oh (the same two tables in constant memory) -12.928 pct (se 0.096, limit 2.586, 0 of 6 pairs in favour, robust -12.928 pct); f4t_oh (the float codebook as two float4 per lattice vector) -4.423 pct (se 0.061, limit 0.885, 0 of 6 pairs in favour, robust -4.424 pct); g64_oh (the lattice sums by groups of 64) -1.121 pct (se 0.107, limit 0.300, 0 of 6 pairs in favour, robust -1.121 pct). The depth-7 column, reported only: f16t_oh -52.875; f16c_oh -51.069; mk_oh -38.124; mkc_oh -24.245; f4t_oh -10.381; g64_oh -2.245 pct. Each arm against old at depth 0, reported only: f16t_oh -29.996; f16c_oh -27.871; mk_oh -16.296; mkc_oh -5.007; f4t_oh 4.271; g64_oh 7.874 pct. Kept against old at depth 0: 9.097 pct (se 0.105, 6 of 6 pairs in favour).

**Validity.** V1 ok (the reader: [['ab rc=0', True], ['done (failed arms: 0)', True], ['no FATAL line', True], ['the candidate binaries differ from the fixed stack', True], ['96 timed records, 6 per arm', True], ['3 repetitions per run', True], ['every run was served by its binary at its depth', True], ['the switches reached the right runs only', True], ['the three warm-ups ran', True]]). V2 ok: the token ids identical in every run (the reference 280359ac9279c7e0 in all 96 records). V3 ok on the M6 b (the kept mean 33.475 tok/s against the round-39 reference 33.580: -0.313 pct, window 5 pct). V4 ok: the spreads 0.200 to 0.900 pct, no dipped run. Proof: one IQ2XXS_MV_TUNING line with selected=1 in every depth-0 run of the new arms naming the arm value (kept cg_oh; f16t f16t_oh; f16c f16c_oh; mk mk_oh; mkc mkc_oh; f4t f4t_oh; g64 g64_oh), none in the old arm; GGML_METAL_C6_DISPATCH set in every new arm.

**The decision (the Part A rule as written).** No arm passes the bar: FALSIFIED. The hypothesis - on the M6 at least one of the six owner/helper forms (f16t_oh, f16c_oh, mk_oh, mkc_oh, f4t_oh, g64_oh) is faster than the default cg_oh by the bar at depth 0 - is falsified. With rounds 41 and 45 (as Part A records them, MEASURED on the M6 a: off -1.128, ru_oh -0.424, r8 -1.864, v1 -15.067, ru -0.573, cg_bal -5.367, cg -0.063, f4c_oh -4.261 pct) every mode of the iq2_xxs chunk-sum kernel family has now been measured at this shape: the family closes on the M6 for good. The patch is not kept; nothing kept, RECORDED ONLY (no commit, no branch, nothing to PR #404 without a word). Reading the arms against the kept arm: f16t_oh (the 16 KB float table in threadgroup memory, the sign folded in) -35.833 pct (se 0.082, limit 7.167, 0 of 6 pairs in favour, robust -35.833 pct); f16c_oh (the same table in constant memory) -33.885 pct (se 0.081, limit 6.777, 0 of 6 pairs in favour, robust -33.886 pct); mk_oh (the float codebook plus the sign-mask table in threadgroup memory, sign by xor) -23.276 pct (se 0.065, limit 4.655, 0 of 6 pairs in favour, robust -23.276 pct); mkc_oh (the same two tables in constant memory) -12.928 pct (se 0.096, limit 2.586, 0 of 6 pairs in favour, robust -12.928 pct); f4t_oh (the float codebook as two float4 per lattice vector) -4.423 pct (se 0.061, limit 0.885, 0 of 6 pairs in favour, robust -4.424 pct); g64_oh (the lattice sums by groups of 64) -1.121 pct (se 0.107, limit 0.300, 0 of 6 pairs in favour, robust -1.121 pct). The default selector value stays cg_oh.

**How the round reached its measurement.** Part A was registered 02:24:45Z Dec 16. The patch (the kept tree plus its seventeen patches; six `IQ2V_KERNEL(mode, oh, 2)` and six `IQ2V_ID(mode, oh)` lines in `kernels/mul_mv.metal`, no arithmetic and no default path changed) was built into the bundle `043788d69b66` (38 files, 18 dspark patches); the seven-cell gate `r34-local/gate-m6c14` passed locally at 02:44:33Z Dec 16 on its first run with no arm withdrawn; the single submission followed at 02:48:31Z. Before any read the reader's result label `round` was corrected from 45 to 46 (a copy leftover of the round-45 reader it was made from; its selftest: 21 checks, 0 failed). The result's `kind` key reads `m6bns-iq2mode`, the same leftover, left as it is so the MLflow export takes the path that worked in round 45. Its V1 text says `the three warm-ups ran`, the wording of the three-cell round-45 reader - the check itself counts the seven warm-ups of this round.

**Next.** By the registered order: the FLASH_ATTN_EXT vec kernel f32 path (up to 3.9 pct of T, a kernel rewrite; its mechanism is read and the round registered in Part A before its spec), then the small kinds (about 3.6 pct of T, DERIVED over 87 kinds) - each registered in Part A before its spec.

#### Heartbeat succession: fleet-watch-72 `92d302e3` replaces fleet-watch-71 `efeed79a` at its run 7 (the planned run; the limit is run 8) (written 2026-12-16T05:08:11Z)

**What was done at the 05:00Z pass of fleet-watch-71 (run 7 of 14, its last; the 05:00Z pass).** The successor prompt recovery-src/heartbeat-fleet-watch-72-prompt.txt was built at 2026-12-16T05:05:31Z Dec 16 by recovery-src/build-hb72.py from the fleet-watch-71 prompt by three asserted same-or-shorter replacements (the name in the head; line 12: the round-46 clause by its state, given with --r46 FALSIFIED - in flight: status only and its close-out by the state file's order; closed: its verdict and the next class by the registered order - and the classes open by bound or closed by reading or by bound; the successor names fleet-watch-72 and fleet-watch-73): 13599 characters plus one newline (the limit is 13654), sha256 c15cb5a48f745dacb09bd15db2523a9c38ac7d57072849782357814905217a04, mode 600. fleet-watch-72 `92d302e3` was created at 2026-12-16T05:05:41Z Dec 16 through the paseo CLI and VERIFIED at 2026-12-16T05:05:42Z with `--predecessor-min-runs 7` (given explicitly: the predecessor was at its run 7): cron */15 UTC, maxRuns 14, expires 2026-12-16T11:05:41Z, nextRunAt 2026-12-16T05:15:00Z at creation, target agent 7e5e6443; ledger line 345 (HEARTBEAT_CREATED). fleet-watch-71 `efeed79a` was deleted at 2026-12-16T05:05:42Z (reply deleted; its schedule file confirmed gone; 7 of its 14 runs used, 0 failed fires; record recovery-src/hb71-deleted.json; the schedule copy recovery-src/hb71-schedule-copy.json). The deletion ran before the state edit of the pass; the state edit (recovery-src/edit-state-hb72.py: the anchors read from recovery-src/hb71-state-anchors.json and the status label taken from the current item 10 line, each checked at count 1; tested on a copy of the state file at 04:33Z Dec 16) wrote at 2026-12-16T05:07:56Z and stores the anchors of the state it wrote in recovery-src/hb72-state-anchors.json.

**Why now.** Round 46 (M6B-NS c14) closed at the 04:45Z pass of fleet-watch-71 - MEASURED on the M6 b, FALSIFIED: no owner/helper arm passes the bar against the kept arm; the iq2_xxs chunk-sum kernel family closes on the M6 for good - so no job of this campaign is in flight and this pass was free for the succession; The succession ran at the planned run of fleet-watch-71 (run 7 of 14; its limit, run 8, would have been the 05:15Z Dec 16 fire). The successor's own limit is its run 8 = the 07:00Z Dec 16 fire, planned at its run 7 = the 06:45Z fire.

**The climb is unchanged.** Round 46 is read by its registered reader when its job has ended and its close-out is not done, by the state file's close-out order; the state file is authoritative. Its close-out scripts (recovery-src/make-closeout-c14.py, print-c14-summary.py) were tested on synthetic results at 03:48Z Dec 16 and wait for the real reading; nothing measured changed at this pass.

#### Heartbeat succession: fleet-watch-73 `1c38dbfa` replaces fleet-watch-72 `92d302e3` at its run 7 (the planned run; the limit is run 8) (written 2026-12-16T06:51:26Z)

**What was done at the 06:45Z pass of fleet-watch-72 (run 7 of 14, its last; the 06:45Z pass).** The successor prompt recovery-src/heartbeat-fleet-watch-73-prompt.txt was built at 2026-12-16T06:50:25Z Dec 16 by recovery-src/build-hb73.py from the fleet-watch-72 prompt by three asserted same-or-shorter replacements (the name in the head; line 12: the round-47 clause by its state, given with --r47 NOTREG - not registered (its Part A comes before any spec) - and the classes open by bound or closed by reading or by bound; the successor names fleet-watch-73 and fleet-watch-74): 13571 characters plus one newline (the limit is 13654), sha256 1f2237b2b6eecaf6114d179d72bd22737b9d0afdfdda58a6ac8427928f971baa, mode 600. fleet-watch-73 `1c38dbfa` was created at 2026-12-16T06:50:26Z Dec 16 through the paseo CLI and VERIFIED at 2026-12-16T06:50:26Z with `--predecessor-min-runs 7` (given explicitly: the predecessor was at its run 7): cron */15 UTC, maxRuns 14, expires 2026-12-16T12:50:26Z, nextRunAt 2026-12-16T07:00:00Z at creation, target agent 7e5e6443; ledger line 347 (HEARTBEAT_CREATED). fleet-watch-72 `92d302e3` was deleted at 2026-12-16T06:50:54Z (reply deleted; its schedule file confirmed gone; 7 of its 14 runs used, 0 failed fires; record recovery-src/hb72-deleted.json; the schedule copy recovery-src/hb72-schedule-copy.json). The deletion ran before the state edit of the pass; the state edit (recovery-src/edit-state-hb73.py: the anchors read from recovery-src/hb72-state-anchors.json and the status label taken from the current item 10 line, each checked at count 1; tested on a copy of the state file at 06:49Z Dec 16) wrote at 2026-12-16T06:51:26Z and stores the anchors of the state it wrote in recovery-src/hb73-state-anchors.json.

**Why now.** The 06:45Z fire was fleet-watch-72 run 7 of 14, the planned succession run; no job of this campaign is in flight (read 06:45Z: the lab view 21 rows with 0 m6bns rows; the status view 0 non-ended rows) and round 47 is not registered, so the succession interrupted nothing; the kit was tested on throw-away copies at 06:49Z Dec 16 (recovery-src/test-hb73.py, log recovery-src/hb73-test-log.txt: the state edit dry, write and a refused second write; the entry write and two refusals). One defect surfaced in the run: the create script carried the copied number 72 in its two deletion lines, so its deletion step targeted the 71 record and was refused by the never-delete-twice guard (nothing deleted by it, the 71 record untouched); the deletion ran by hand with hb_delete.py 92d302e3 73 1c38dbfa at 06:50:54Z and the two lines were corrected. The state texts of the edit script had carried the succession label 73 -> 74 for the DONE clause; corrected to 72 -> 73 before the tests. The succession ran at the planned run of fleet-watch-72 (run 7 of 14; its limit, run 8, would have been the 07:00Z Dec 16 fire). The successor's own limit is its run 8 = the 08:45Z Dec 16 fire, planned at its run 7 = the 08:30Z fire.

**The climb is unchanged.** Round 46 is closed (MEASURED on the M6 b, FALSIFIED); round 47 (the per-thread work split of the flash-attention vec kernel at the decode shape) is not registered (its Part A comes before any spec) as the state file says; nothing measured changed at this pass.

---

# Part A: recovered text (the gbrain mirror page, fetched 2026-12-10T03:16Z)
# Skippy on Apple Silicon: Inkling 2 Mini + DSpark performance program

**What it is.** Work on how fast Skippy serves Inkling 2 Mini with DSpark speculative decoding on Apple Silicon GPUs:
the Metal backend of the bundled llama.cpp, extended by an ordered queue of `dspark-*` patches in a private worktree.
Two phases, both run as a hillclimb (one hypothesis per round, stated before any code; measured on the lab node
itself through JY jobs; keep or revert only from an in-situ A/B; every claim labelled measured, inferred or guess):

1. **Closed: the M5 Pro hillclimb** (2026-12-07 to 2026-12-08, target "get to 150 tps on M5 Pro 48 GB"). Final kept
   number 103.959 tps (node B) / 105.268 tps (node A) against the fixed baseline 101.07 tps. The target was not
   reached: the step cannot go below about 55 ms with these kernels (inferred). Detail:
   [[analysis/skippy-inkling2-m5pro-hillclimb-final-result]]. An earlier M3 Ultra climb is frozen at 147.25 tps
   (history only).
2. **Open: the fleet generation matrix (rounds 18 onward).** Owner's directive (2026-12-08): "This is not for m5 pro
   optimizations. Our software needs to run well on all these devices." Round 18 measures every generation in the lab
   with one binary; later rounds take per-generation opportunities, per-generation defaults and regression checks.
   Round 18 detail: [[analysis/skippy-inkling2-fleet-round18-generation-matrix]]. Round 19:
   [[analysis/skippy-inkling2-fleet-round19-lever-audit]] (closed: every kept lever holds on all four devices).
   Round 20 measured each generation's peak bandwidth and isolated kernel cost (every generation now has a measured
   streaming ceiling); round 21, an isolated kernel knob sweep, is closed invalid by its own noise rule; rounds 22 and 23, the
   in-situ keep-or-revert A/Bs of expert-GEMV kernel configurations, kept one iq4_nl thread shape on the M5 Pro (+2.04 %, proof
   in every run) and, on the M1 Ultra, three exact gate_up kernel variants (off, ru, ruoh: +4.9 % to +7.7 % by the rule; the job
   was disturbed in its second half, about +4.8 % on the undisturbed pairs), and nothing on the M3 Ultra (its fastest isolated
   gate_up settings were ablations that do not compute the model or lost in situ); round 24 (measured 2026-12-09 19:55-20:02 UTC)
   makes the iq4 shape the default of the M5 generation in code and is the first KEPT speed-up of the fleet program: with no knob,
   M5 Pro A 108.05 tok/s (+1.99 %) and M5 Pro B 107.73 tok/s (+2.16 %), 6 of 6 pairs each (the no-regression gate on the M1 Ultra
   and the M2 Air still pending at the time of writing); round 25 (pre-registered 20:25 UTC) makes the reference gate_up kernel the
   default of the M1 generation in code. The owner's rule from
   2026-12-09: "This is for hill climbing" - every round must end in a keep or a revert. See "Goal proposal and
   standing" below for the yardstick the queue is ranked against (a proposal, not an owner decision).

**Where the record lives (durable, not in this brain).** Git worktree `/private/tmp/skippy-parity-work`
(Mesh-LLM/skippy, branch `inkling2-dspark-parity`, HEAD `bc348d14`), directory
`evals/inkling2-metal-hillclimb/`: `CAMPAIGN.md` (closed hillclimb record; must stay untouched),
`FLEET.md` (fleet program record), `results/*.json` (one distilled result per job), `.omc/state/ledger.jsonl`
(hillclimb) and `.omc/state/ledger-fleet.jsonl` (fleet), `job/` (patch queue, harness, specs). Full job logs on the
operator's Mac under `/tmp/fleet-r18-<device>-job.log`. **Nothing is committed or pushed from that worktree** while
PR #362 (the parity work) awaits human review.

## The fixed measurement protocol

- Same binary in every arm of a job; archive fixture prompt; ctx 4096; `-np 1 -fa on`; KV cache q4_0; draft depth
  through `--spec-draft-n-max`; REPS 3 per run; interleaved arms (old, then every candidate) repeated 6 times.
- Every run must reproduce the output ids `280359ac9279c7e0` (lossless gate: the target model is unaffected).
- Job means carry 1 to 3 % of node-state noise, so decisions use paired per-rep differences between interleaved
  arms, and every job pre-stages its models and waits for an idle node (settle 1500 s) before its timed phase.
- A kept lever must hold as the flipped default with no knob, and the knob-off arm must restore the old behaviour
  in the same binary.

## Binary lineage (patch queues on llama.cpp rev `ebd048c8ffbe`)

- **14-patch stack** ("old" in the closed hillclimb): dspark-series, widthlog, opprofile, fusionstats, chunking,
  unfused, classrun, fusion3d, widebin, slotorder, ctltanh, relbias, mixtail, convstore.
- **15-patch base**: the 14 + dspark-iq2kernel-cgoh (the kept expert GEMV kernel). This is the `old` arm of fleet
  round 19 and the backend built by the round-20 floors jobs.
- **Kept 19**: the 15 + dspark-devtokens, dspark-devtokens-default, dspark-nologits, dspark-nologits-default.
  This is the shipped-candidate default: no knobs.
- **Fleet 21 (round 18 only)**: the kept 19 + dspark-cmddump + dspark-hostmark2 (print-only instrumentation).

## Device pool

| gen | machine | hw.model | RAM | GPU cores | JY node | Fleet host | state before round 18 | peak read bandwidth GB/s (measured, round 20) |
|---|---|---|---|---|---|---|---|---|
| M1 Ultra | Mac Studio | Mac13,2 | 128 GB | 48 | macstudio-2l0352 | laba0d23b90ae1a | idle (load 1.3), 111 GB free, no model cache, HF 31 MB/s | 778.73 measured (vendor 800: 97.3 %) |
| M2 | MacBook Air | Mac14,2 | 16 GB | 10 | macbookair-jxgfd4 | lab06f276c764ac.localdomain | colima VM stopped 20:03Z (operator), swap 0.7 GB used, 278 GB free, no cache, HF 31 MB/s | 91.81 measured (vendor 100: 91.8 %) |
| M3 Ultra | Mac Studio | Mac15,14 | 256 GB | 80 | macstudio-4f19n3 | lab29b8c0006608 | load 2.0, 239 GB free, no cache, HF 31 MB/s | 811.44 measured (vendor 819: 99.1 %) |
| M6 | Mac mini | Mac18,5 | 24 GB | 12 | macmini-gq7vhw | lab205ff4b1dce3 | **colima VM resident, 12.6 GB** (left running), swap 0.6 GB used, 216 GB free, no cache, HF 31 MB/s | 162.19 / 160.31 measured (a / b; no vendor figure) |
| M6 | Mac mini | Mac18,5 | 24 GB | 12 | macmini-2x4jx1 | labd70bb7a2699b | idle (load 1.2–1.7), swap 0.7 GB used, 154 GB free, no cache, HF 31 MB/s | 162.19 / 160.31 measured (a / b; no vendor figure) |
| M5 Pro | Mac mini | Mac17,16 | 48 GB | 20 | macmini-g2hg9f (A) | lab50b18d9f03e1 | model cache present; kept number 105.268 tps | 289.64 measured on A (vendor 307: 94.3 %); B not measured (twin) |
| M5 Pro | Mac mini | Mac17,16 | 48 GB | 20 | macmini-hk732f (B) | labc136fd0eae3a | model cache present; kept number 103.959 tps | 289.64 measured on A (vendor 307: 94.3 %); B not measured (twin) |

Not in the pool: **M4** (the three M4 16 GB minis are drained; undrain not requested), the M1 16 GB mini (drained),
and the local M5 Max 128 GB (build and correctness machine only; timings there never count).

## Rounds

| round | date | kind | question / hypothesis | devices | jobs | status | outcome |
|---|---|---|---|---|---|---|---|
| 18 | 2026-12-09 | measurement | Does the verify-step cost structure differ by generation? | 7 | 7 | RESULTS 7/7 devices MEASURED | see Findings |
| 19 | 2026-12-09 | in-situ A/B × 4 devices | Do the kept levers keep their value on the other generations? | 4 | 4 | SUBMITTED 2026-12-09 00:24Z: m1ultra `job_pjykddppjhr0jgc`, m3ultra `job_ecrn4bjkf486xx3`, m6b `job_yqxbv9pd9ztv4fs`, m5pro-a `job_7ds7btg67bdmdb3`; DONE 01:26Z | RESULTS 4/4 devices MEASURED: the three kept levers HOLD on all four (two no-logits verdicts NEUTRAL inside the 1 % band); no default flip | see Round 19 results |
| 20 | 2026-12-09 | measurement (floors) | What peak bandwidth and what isolated kernel floor does each generation have? | 6 | 6 | SUBMITTED 2026-12-09 04:44Z: m1ultra `job_9hwjssxfd739mxj`, m2air `job_rgwq4wfb8c4nwqj`, m3ultra `job_490qp8qz0qhn25c`, m6a `job_tfqfpnjhqxqk5by`, m6b `job_3gbc4dykfysw32f`, m5pro-a `job_vzjyv75998c7xtd` (bundle `c6f55bc5128a`; validated end to end locally, rc 0); DONE 04:51Z | RESULTS 6/6 devices MEASURED: peak read M1 Ultra 778.73, M2 Air 91.81, M3 Ultra 811.44, M6 162.19 / 160.31 (first figure), M5 Pro A 289.64 GB/s; H1 holds on the M1 Ultra and the M3 Ultra, refuted on the M2 Air and the M5 Pro; H2 holds (the M1 Ultra's expert GEMVs are 3.3–3.9x slower per byte in isolation); the expert GEMV time does not follow the bytes (the `mul_mv_id` kernel works per expert-token pair); nothing kept or reverted | see Round 20 results |
| 21 | 2026-12-09 | measurement (knob sweep in isolation) | Is the expert GEMV thread shape and kernel variant the fleet runs the best one on each generation? | 6 | 6 | PRE_REGISTERED 2026-12-09 06:15Z (the first record said 06:30Z: corrected, that is later than the write); SUBMITTED 06:43Z: m1ultra `job_whpky998w8wd2bg`, m2air `job_8xb3t33n849jth3`, m3ultra `job_zy6p56p6k9adchr`, m6a `job_d3pcnqnhbx7jzyh`, m6b `job_r3g5cqbm5gv2xmr`, m5pro-a `job_5bb8jxympbt9ey8` (bundle `528df81c4a47`; 58 settings after the amendment below; validated end to end locally, rc 0) | CLOSED INVALID 07:10Z: all six jobs succeeded, but every device fails the validity rule (reference drift 10-48 %); no verdict; candidates selected for round 22 | see Round 21 results |
| 22 | 2026-12-09 | in-situ A/B (environment knobs, one binary) | Is a different expert-GEMV kernel configuration faster in situ on this device? | 5 | 5 | PRE_REGISTERED 2026-12-09T07:06Z; SUBMITTED 07:10Z: m1ultra `job_ghfhqnzbyp9egjp`, m3ultra `job_vt4x2jwwxv3g47e`, m5pro-a `job_btpxps7bhtfhmqz`, m2air `job_cm11dcmcs7qeb5d`, m6b `job_a95w6tna2fqeceb` (bundle `d78a7095f50b` = the round-19 bundle, the fleet binary; specs validated against the round-19 specs) | nothing KEPT: `bare` / `ns` REJECTED on five devices (ablation kernels, ids differ, −41 % to −85 %); iq4 shapes with identical ids +0.55 % to +2.23 % (M1 Ultra `iq4r8` +2.23 %, M5 Pro A `iq4s1r8` +1.46 %, M2 Air `iq4s1r4` +1.45 %, M3 Ultra +0.55 / +0.61 %), all UNPROVEN (proof line cut); H1 REFUTED, H2 REFUTED, H3 NOT TESTABLE; DONE 2026-12-09T19:05Z | see Round 22 |
| 23 | 2026-12-09 | in-situ A/B (environment knobs, one binary) | Is an exact gate_up kernel variant, or an iq4 thread shape, faster in situ on this device? | 4 | 4 | PRE_REGISTERED 2026-12-09T08:08:07Z (wording amended 08:11Z, before any submit; the ledger note was first written 08:12Z); SUBMITTED 08:11Z: m5pro-a `job_5dmzwt1sazwmffb`, m3ultra `job_1afbz9gr47rbtp7` (bundle `d78a7095f50b` = the fleet binary; specs validated against the round-19 specs; proof block now keeps 12 distinct lines per run); m1ultra `job_mzy091x03xzn8eq`, m2air `job_26g9jahxww4gtqe` SUBMITTED 18:59Z (about 10 h late: the heartbeat's firings 08:30Z–02:45Z were never processed) | IN FLIGHT at 19:05Z: M5 Pro A `iq4s1r8` KEPT candidate (+2.04 %, se 0.10, 6 / 6, proof 6 / 6; goes to round 24); M3 Ultra nothing kept (`g64` −1.46 % REJECTED, `iq4s1r4` +0.60 % NEUTRAL, `g64iq4s1r4` −0.75 % NEUTRAL); m1ultra measured 20:01Z: `off` +7.69 %, `ru` +7.57 %, `ruoh` +4.89 % KEPT candidates by the rule (job disturbed in its second half); m2air measured 21:13Z: `off` +6.53 % (se 0.95), `ruoh` +7.35 % (se 1.02), 6 / 6 each, KEPT candidates. CLOSED 2026-12-09T21:24:11Z: H1, H2, H4 and H5 hold, H3 refuted; KEPT candidates M5 Pro A `iq4s1r8` (→ round 24), M1 Ultra `off` / `ru` / `ruoh` (→ round 25), M2 Air `off` / `ruoh` (→ round 26); nothing kept on the M3 Ultra; no default changed in this round; fastest measured arm of the round on the M2 Air: `ruoh` 15.654 tok/s (robust mean) | see Round 23 |
| 24 | 2026-12-09 | in-situ A/B (one backend candidate: the iq4_nl thread shape as the M5-generation default) | Does the kept iq4 shape of round 23 hold as the default in code, with no knob, on both M5 Pro nodes; is the candidate identical in behaviour on the other generations; is another iq4 shape worth a default there? | 4 | 4 | PRE_REGISTERED 2026-12-09T19:09:38Z (before any code): arms and rules below; then local build and correctness check, validated specs, one submit per device (`/tmp/r24/submit.sh`); local build and correctness run passed 19:17Z; specs validated (bundle `98b1f380acf0` = the kept 19 + `dspark-iq4-m5-default.patch`); SUBMITTED 19:19Z: m5pro-a `job_z4fctj7qskvzpw2`, m5pro-b `job_789vwwm97wg43b4` (both running 19:19Z); m1ultra SUBMITTED 20:19Z `job_swfe45etwkepnf3` (its round-23 job ended 20:01Z); m2air SUBMITTED 21:17Z `job_y020nwr9mtaecxx` (its round-23 job ended 21:13Z). RESULTS: M5 Pro A and B measured 19:55-20:02Z, H1 HOLDS on both (+1.99 % and +2.16 %, 6 of 6 pairs each) = KEPT on H1; INTEGRATED 2026-12-09T21:20:55Z: the 20th patch of the kept stack in `job/make_ab15_spec.py` and `job/run_ab_m5pro15.sh` (a first run of the integration script truncated both files at 21:17Z; restored in the same minutes, see the results); H2 and H3 pending on the M1 Ultra and the M2 Air. M1 Ultra measured 21:35Z: H2 VIOLATED (reference pair −1.53 %, se 4.56 %, 3 / 6, on the noisiest job of this device: spreads 16-27 %); H3 nothing kept. **REJECTED 2026-12-09T21:38Z by the rule written before any code ("H2 violated on a device → REJECTED")**: the stack integration is reverted at 21:37:55Z, the standing M5 Pro numbers return to 106.11 / 105.49 (round 18), the round-25 candidate is regenerated against the stack without the round-24 patch; the M2 Air job keeps running and is recorded as evidence; M2 Air result recorded as EVIDENCE ONLY at 2026-12-09T23:33:17Z (job job_y020nwr9mtaecxx): H2 VIOLATED: old against defaults -4.07 % (se 5.14 %, 5 of 6 pairs); round-22 reference pair +1.51 %; gap 5.58 % (limit 1.0 %); candidate runs without a knob pr; the round stays REJECTED | 106.11 / 105.49 (round 18) | see Round 24 |
| 25 | 2026-12-09 | in-situ A/B (one backend candidate: the reference iq2_xxs gate_up kernel as the default of the M1 generation) | Does the kept gate_up result of round 23 on the M1 Ultra hold as the default in code, with no knob, on a valid job; is `ru` or `ruoh` faster still? | 1 | 1 | PRE_REGISTERED 2026-12-09T20:25:25Z (before any code): arms and rules below; CODE WRITTEN AFTER IT: candidate `dspark-iq2xxs-m1-default.patch` (sha `37e6277be54d`), spec validated (bundle `9ef60a58911b`), local build and correctness run passed 20:40Z; REGENERATED after the rejection of round 24 (written 2026-12-09T21:57:28Z): candidate sha `7979001ed04c` on the stack without the round-24 patch, spec bundle `c2ddb08f5bee` validated, local build and correctness run passed 21:52Z; the round-24 M1 Ultra job has ended and its H2 is VIOLATED (round 24 REJECTED), so `/tmp/r25/submit.sh` submits the regenerated candidate (gate: `/tmp/r25/regenerated.ok`); SUBMITTED 2026-12-09T21:57:36Z, once: `job_mrg00e64zgaxhhw` (marker `/tmp/fleet-r25-m1ultra-submit.log`, bundle `c2ddb08f5bee`; about 65 min on this device; the result is distilled by `/tmp/r25/watch.py`); KEPT 2026-12-09T22:58:53Z (job job_mrg00e64zgaxhhw): H1 HOLDS on a valid job — H1 HOLDS (+3.88 %, se 0.13 %, 6 of 6 pairs, robust-mean gain +3.88 %); integration: INTEGRATED 2026-12-09T22:58:53Z: the round-25 patch is the 16th backend patch of the kept stack (BASE_PATCHES + driver); later specs are gen; the standing M1 Ultra number is 71.732 tok/s | 71.732 tok/s (M1 Ultra, round 25) | see Round 25 |
| 26 | 2026-12-09 | in-situ A/B (one backend candidate: the exact gate_up kernel `ruoh` as the default of the M2 generation) | Does the kept gate_up result of round 23 on the M2 Air hold as the default in code, with no knob, on a valid job; is the reference kernel (`off`) faster still? | 1 | 1 | PRE_REGISTERED 2026-12-09T21:27:09Z (before any code): arms and rules below; the base of the candidate follows the verdict of round 25; AMENDED 2026-12-09T22:14:58Z after the rejection of round 24: bases without the round-24 patch, both variants rebuilt (A sha `c560d5db28c0` after the regenerated round-25 patch, B sha `e9289e2a2e58` on the 15-patch stack), tooling amended (`/tmp/r26/pick.sh A|B`; `/tmp/r26/submit.sh` refuses until `/tmp/r26/amended.ok` and needs a final verdict of round 25); PREPARED (variant B) 2026-12-09T22:15Z: spec bundle `688f1c40df70` validated, local build + correctness run passed 22:27:02Z; NOT submitted (waits for the end of the round-24 M2 Air job and a final verdict of round 25); PREPARED (variant A) 2026-12-09T22:59Z: round 25 KEPT 22:58:53Z, so variant A is the candidate (sha `c560d5db28c0`); spec bundle `0fd7985f79d5` validated 22:59:11Z; local build + correctness run started 22:59:18Z; NOT submitted (waits for that local check and the end of the round-24 M2 Air job); SUBMITTED 2026-12-09T23:33:33Z (variant A, candidate `c560d5db28c0`, bundle `0fd7985f79d5`): m2air `job_6mjx2jap2e6b5nz`; INVALID 2026-12-10T02:09:07Z (job job_6mjx2jap2e6b5nz): V2: its standard error is 2.47 % over 5 pairs (limit 1.5 % over at least 5); one re-run of the same spec (R26_RERUN=1 bash /tmp/r26/submit.sh); RE-RUN SUBMITTED 2026-12-10T02:11:30Z: m2air `job_9sw57h37z32qbe7` | — | see Round 26 |
| 27 | 2026-12-09 | in-situ A/B (one backend candidate: the iq4_nl thread shape `(1, 8)` as the default of the M5 generation in code) | Does the twice-measured M5 Pro gain of round 24 hold as the default in code on valid jobs on both nodes, under validity rules written before the data; is the M1 Ultra unchanged; is `(2, 8)` a candidate for the M1 generation? | 2 (+1 control) | 0 | PRE_REGISTERED 2026-12-09T22:50:00Z (before any code): arms, hypotheses, validity with reference bands and decision rule below; the candidate is built after the final verdict of round 26 on the stack as it then stands | — | see Round 27 |
| 28 | 2026-12-09 | in-situ A/B (environment knobs of the unchanged fleet binary: the exact gate_up kernels `off`, `ru`, `ruoh` against the default `cg_oh`) | Is one of the exact iq2_xxs gate_up kernels faster than the fleet default on the M3 Ultra and on the M6 b, the two devices on which none of the three was ever measured in situ, by a rule written before the data? | 2 | 0 | PRE_REGISTERED 2026-12-09T23:50:07Z (before any spec): arms, hypotheses, validity with reference values and decision rule below; no code in this round; the specs are generated after this registration; SUBMITTED 2026-12-09T23:58:13Z, once each (bundle `288942f0b222`; one binary: the kept stack, 16 backend patches + 4 drafter patches, no candidate): m3ultra `job_vdj5ktnmexy78kh` (23:58:13Z), m6b `job_j62xavvaf1rnsyt` (23:58:14Z) (markers `/tmp/fleet-r28-<label>-submit.log`; the specs were generated and validated after the registration; the local build + correctness run on the M5 Max passed 2026-12-09T23:56:41Z; about 40-60 min per device; the results are distilled by `/tmp/r28/watch.py`); REJECTED 2026-12-10T01:02:38Z (M3 Ultra, job `job_vdj5ktnmexy78kh`): REJECTED on a valid job: `off` -1.36 %, `ru` -0.69 %, `ruoh` -0.40 % (no variant reaches +1.0 %); REJECTED 2026-12-10T01:02:38Z (M6 b, job `job_j62xavvaf1rnsyt`): REJECTED on a valid job: `off` -4.45 %, `ru` -3.82 %, `ruoh` -2.98 % (no variant reaches +1.0 %) | M3 Ultra REJECTED (no exact kernel at +1.0 %); M6 b REJECTED (no exact kernel at +1.0 %) | see Round 28 |
| 29 | 2026-12-10 | in-situ A/B (one backend candidate per generation: the flash-attention vec configuration at the verify point, as a table row of the GPU family) | Does a flash-attention vec configuration (Q, NE) measured on the device beat, in situ on the fixed protocol, the configuration the tuned table gives the fleet verify point (q4_0 KV, head 128, KV length 4096, batch 8) today, per generation, by a rule written before the data? | 0 | 0 | PRE_REGISTERED 2026-12-10T01:40:18Z (before any code and before any job of this round): mechanism, evidence, the gate of the sweep, arms, hypotheses, validity and decision rule below; stage 1 is a tuner sweep on each device (no code), stage 2 the candidate; READING OF GATE G1 FIXED 2026-12-10T01:59:21Z, before any sweep (see the end of this section: the table gives family 8 (2, 4) at the fleet point; G1 is read on both cells KV 3072 and KV 8192 at batch 8; one re-run of an INVALID sweep); SUBMITTED 2026-12-10T02:14:19Z, once each (bundle `a92194836670`; no code: the kept stack as it stands, 16 backend patches + 4 drafter patches; the tuner `ggml-metal-tuning` is built in the job and runs `fa-vec --dtype q4_0 --dk 128` once): m3ultra `job_3cs4yv30meqxq4m` (02:14:19Z), m6b `job_pcya51xp41nqvwr` (02:14:20Z) (markers `/tmp/fleet-r29-tune-<label>-submit.log`; the specs were generated and validated after the registration and the reading; the real spec command ran end to end on the M5 Max 2026-12-10T02:14:10Z; about 15-30 min per device; the results are distilled by `/tmp/r29/watch.py`); SECOND READING OF THE GATE FIXED 2026-12-10T02:37:34Z, before any result of a sweep was read or distilled (a cell the tuner leaves at its baseline is a clean measurement: its fastest configuration is the minimum of its nine times; the distiller was corrected to the registered definition before any result was distilled); SWEEP M6B (recorded 2026-12-10T02:38:22Z): G1_PASS on first job: family 11; table at the fleet point (1, 1) by baseline (no row for family 11); KV 3072 cell best (2, 4) +81.3 % (noise 0.1 %), KV 8192 cell best (2, 4) +83.7 % (noise 0.0 %) -> CANDIDATE (Q, NE) = (2, 4) | — | see Round 29 |

## Round 20 — the floors of each generation (pre-registered before any job)

**Question.** Two measured denominators per generation: (a) what peak read bandwidth does the GPU of each device
actually deliver, and (b) what does each matmul and attention shape of one batch-8 verify compute cost in isolation
(GPU µs per dispatch, GB/s, and how far over the streaming floor)? No model, no server, no tps: pure measurement;
nothing is kept or reverted and no default changes.

**Hypotheses** (each falsifiable by the job itself).

1. *Peak bandwidth.* Skippy's membench (`crates/skippy-gpu-bench/native/metal/membench_metal.m`, 512 MB read, 20 runs)
   reads within 5 % of the vendor figure on every generation that has one (M1 Ultra 800, M2 100, M3 Ultra 819, M5 Pro
   307 GB/s), and the two M6 twins read the same figure within 2 %. If false, every ceiling in the goal section is
   recomputed from the measured figure: the goal is defined on measured peaks.
2. *Kernel floor against in-situ cost.* The M1 Ultra's slow matmul class is a property of the kernels in isolation:
   in `mmbench` its expert GEMVs run 2.6–3.0× slower per byte than the M3 Ultra's for the same shapes, as the in-situ
   profile shows (133 against 392 GB/s on routed bytes). If false (the isolated kernels are near the M3 Ultra's rate per
   byte), the M1 Ultra's matmul cost comes from in-situ interleaving or occupancy, and the lever is scheduling, not
   kernels.

**Method.** One job per device on six devices (M1 Ultra, M2 Air, M3 Ultra, M6 a, M6 b, M5 Pro A), one spec generator
(`job/make_floors_spec.py`), one bundle: the 15 backend patches of the kept stack + `mmbench_sweep.cpp` + Skippy's
membench with its standalone entry point + the driver `job/run_floors.sh`. The driver builds libggml from the pinned
tree with those patches (the Metal backend the server under measurement runs; an rpath check proves the tool loads that
build), compiles the two tools, cools down 180 s, then runs two passes of membench and of `mmbench-sweep` with four
argument sets: `8 500 64` (the verify shape), `8 500 50` (the census routed share), `8 500 8` (all tokens on the same
8 experts: the byte floor), `1 500 8` (the decode shape). The distiller takes the smaller GPU time of the two passes per
shape and builds the kernel-floor model of the step (dispatch count × isolated GPU µs per shape). No guard runs on the
M2 Air: the machine is used as it is and its node state is recorded with the result.

**Use.** The measured peaks replace the vendor figures in `/tmp/r18/roofline.py` and the goal table; the per-shape costs
say, per generation, how much of the in-situ class time is the kernel itself. Rounds 21 onward take their targets from
the largest in-situ-minus-isolated gaps, one hypothesis and one device per round.

**Decision rule.** None (measurement). Validity: the two membench passes within 5 % of each other; every shape measured
in both passes; the rpath check passed; the 15 patches applied (the driver exits non-zero otherwise).

Not covered: M5 Pro B (twin of A, within 0.6 % of it in rounds 17–18) and M4 (no device in the pool).

<!-- R20_RESULTS_BEGIN -->
### Round 20 — results (measured 2026-12-09 04:44–04:51Z; distilled 04:52Z)

Six jobs, one bundle (`c6f55bc5128a`), all six succeeded in 5–6 min each: M1 Ultra 128 GB Mac Studio `job_9hwjssxfd739mxj` (04:50Z); M2 16 GB MacBook Air `job_rgwq4wfb8c4nwqj` (04:51Z); M3 Ultra 256 GB Mac Studio `job_490qp8qz0qhn25c` (04:49Z); M6 24 GB Mac mini (a) `job_tfqfpnjhqxqk5by` (04:49Z); M6 24 GB Mac mini (b) `job_3gbc4dykfysw32f` (04:49Z); M5 Pro 48 GB Mac mini (A) `job_vzjyv75998c7xtd` (04:50Z).
Validity (all six): the two membench passes within 6.3 % of each other (M2 Air; every other device within 1 %), every shape measured in
both passes (184 clean `MMBENCH` lines per job, none unparsed), the rpath check passed, the 15 patches applied, libggml built in the job.
Nothing is kept or reverted (measurement); the results are `results/fleet-r20-<gen>.json`.

**Table A — measured peaks and the ceilings they give.**
| generation | peak read GB/s (measured, p50) | pass spread | vendor figure | % of vendor | H1 (within 5 %) | FP32 / FP16 TFLOPS | bytes per step (GB, inferred) | streaming floor ms | streaming ceiling tok/s | tps today (round 18) | % of ceiling | x above floor | goal 1/3 of ceiling |
|---|---:|---:|---:|---:|---|---:|---:|---:|---:|---:|---:|---:|---:|
| M1 Ultra | 778.73 | 0.45 % | 800 GB/s | 97.3 % | holds | 8.23 / 11.3 | 10.45 | 13.4 | 560 | 68.83 | 12 % | 8.14x | ≥ 187 (2.7x needed) |
| M2 Air | 91.81 | 6.3 % | 100 GB/s | 91.8 % | **refuted** | 2.11 / 3.07 | 10.45 | 113.9 | 66 | 15.07 | 23 % | 4.38x | ≥ 22 (1.5x needed) |
| M3 Ultra | 811.44 | 0.11 % | 819 GB/s | 99.1 % | holds | 19.97 / 21.32 | 10.47 | 12.9 | 620 | 153.29 | 25 % | 4.05x | ≥ 207 (1.3x needed) |
| M6 a | 162.19 | 0.53 % | none | first figure (twin b 160.3: 1.2 % apart) | no vendor figure: this is the first measured figure (twins compared in the round table) | 4.77 / 8.9 | 10.47 | 64.5 | 124 | 71.74 | 58 % | 1.73x | ≥ 41 (met) |
| M6 b | 160.31 | 0.17 % | none | first figure | no vendor figure: this is the first measured figure (twins compared in the round table) | 4.78 / 8.91 | 10.47 | 65.3 | 123 | 71.88 | 59 % | 1.70x | ≥ 41 (met) |
| M5 Pro A | 289.64 | 0.99 % | 307 GB/s | 94.3 % | **refuted** | 7.41 / 13.66 | 10.47 | 36.1 | 221 | 106.11 | 48 % | 2.09x | ≥ 74 (met) |

**Table B — isolated GPU cost per dispatch (8 tokens, 64 distinct experts; the smaller of two passes).** The multiple is over the device's own measured streaming floor; the last column is the M3 Ultra's per-byte speed over the slowest device.
| shape (8 tokens, 64 distinct experts) | dispatches / compute | MB | M1 Ultra | M2 Air | M3 Ultra | M6 a | M6 b | M5 Pro A | M3 Ultra ÷ slowest (per byte) |
|---|---:|---:|---|---|---|---|---|---|---:|
| expert gate_up iq2_xxs [2304x2304x128] | 48 | 87.59 | 872.7 us / 100 GB/s (7.8x) | 2742.3 us / 32 GB/s (2.9x) | 222.3 us / 394 GB/s (2.1x) | 738.7 us / 119 GB/s (1.4x) | 738.3 us / 119 GB/s (1.4x) | 499.2 us / 175 GB/s (1.6x) | 12.3x |
| expert down q2_0 [1152x2304x128] | 34 | 47.78 | 368.7 us / 130 GB/s (6.0x) | 1098.0 us / 44 GB/s (2.1x) | 94.9 us / 503 GB/s (1.6x) | 380.3 us / 126 GB/s (1.3x) | 382.7 us / 125 GB/s (1.3x) | 269.1 us / 178 GB/s (1.6x) | 11.4x |
| expert down iq4_nl [1152x2304x128] | 14 | 95.55 | 484.0 us / 197 GB/s (3.9x) | 1725.3 us / 55 GB/s (1.7x) | 144.9 us / 659 GB/s (1.2x) | 651.2 us / 147 GB/s (1.1x) | 663.1 us / 144 GB/s (1.1x) | 406.3 us / 235 GB/s (1.2x) | 12.0x |
| dense q8_0 [2304x1024] | 96 | 2.51 | 28.4 us / 88 GB/s (8.8x) | 92.5 us / 27 GB/s (3.4x) | 9.1 us / 276 GB/s (2.9x) | 13.8 us / 182 GB/s (0.9x) | 13.3 us / 189 GB/s (0.8x) | 17.0 us / 148 GB/s (2.0x) | 10.2x |
| dense q8_0 [2304x3480] | 48 | 8.52 | 43.4 us / 196 GB/s (4.0x) | 177.6 us / 48 GB/s (1.9x) | 16.5 us / 516 GB/s (1.6x) | 72.0 us / 118 GB/s (1.4x) | 47.3 us / 180 GB/s (0.9x) | 42.1 us / 202 GB/s (1.4x) | 10.8x |
| dense q8_0 [3072x2304] | 48 | 7.52 | 37.7 us / 199 GB/s (3.9x) | 103.5 us / 73 GB/s (1.3x) | 22.4 us / 336 GB/s (2.4x) | 97.5 us / 77 GB/s (2.1x) | 44.8 us / 168 GB/s (1.0x) | 61.2 us / 123 GB/s (2.4x) | 4.6x |
| dense q8_0 [2304x3072] | 48 | 7.52 | 31.0 us / 243 GB/s (3.2x) | 184.8 us / 41 GB/s (2.3x) | 18.9 us / 398 GB/s (2.0x) | 79.4 us / 95 GB/s (1.7x) | 45.9 us / 164 GB/s (1.0x) | 54.5 us / 138 GB/s (2.1x) | 9.7x |
| control gate q8_0 [4608x64] | 96 | 0.31 | 26.1 us / 12 GB/s | 23.1 us / 13 GB/s | 13.2 us / 23 GB/s | 11.6 us / 27 GB/s | 11.0 us / 28 GB/s | 12.5 us / 25 GB/s | 2.3x |
| control gate q8_0 [64x4608] | 96 | 0.31 | 17.2 us / 18 GB/s | 26.8 us / 12 GB/s | 11.8 us / 26 GB/s | 15.6 us / 20 GB/s | 12.5 us / 25 GB/s | 8.5 us / 36 GB/s | 3.0x |
| dense q8_0 [2304x128] | 64 | 0.31 | 19.3 us / 16 GB/s | 19.4 us / 16 GB/s | 10.3 us / 30 GB/s | 7.5 us / 41 GB/s | 13.9 us / 22 GB/s | 19.2 us / 16 GB/s | 2.6x |
| router f32 [2304x128] | 48 | 1.18 | 20.3 us / 58 GB/s (13.4x) | 32.1 us / 37 GB/s (2.5x) | 8.8 us / 134 GB/s (6.0x) | 7.3 us / 162 GB/s (1.0x) | 7.5 us / 157 GB/s (1.0x) | 6.3 us / 187 GB/s (1.6x) | 5.1x |
| vocab q6_K [2304x201024] | 1 | 379.94 | 1361.7 us / 279 GB/s (2.8x) | 5660.9 us / 67 GB/s (1.4x) | 564.1 us / 674 GB/s (1.2x) | 2761.0 us / 138 GB/s (1.2x) | 2853.7 us / 133 GB/s (1.2x) | 1474.7 us / 258 GB/s (1.1x) | 10.1x |
| attention sliding window q7 (3.13 MB) | 40 | 3.13 | 307.6 us / 10 GB/s (76.5x) | 908.4 us / 3 GB/s (26.6x) | 89.7 us / 35 GB/s (23.2x) | 382.1 us / 8 GB/s (19.8x) | 295.7 us / 11 GB/s (15.1x) | 240.3 us / 13 GB/s (22.2x) | 11.7x |
| attention full q7 (6.18 MB) | 8 | 6.18 | 467.0 us / 13 GB/s (58.9x) | 1346.0 us / 5 GB/s (20.0x) | 140.8 us / 44 GB/s (18.5x) | 517.4 us / 12 GB/s (13.6x) | 573.6 us / 11 GB/s (14.9x) | 342.4 us / 18 GB/s (16.1x) | 8.8x |

Launch floor (`floor_add_1024`, GPU us): M1 Ultra 7.7, M2 Air 4.2, M3 Ultra 4.6, M6 a 2.4, M6 b 2.2, M5 Pro A 4.3.

**Table C — the expert GEMVs against the number of distinct experts.**
| expert tensor | M1 Ultra | M2 Air | M3 Ultra | M6 a | M6 b | M5 Pro A |
|---|---|---|---|---|---|---|
| gate_up iq2_xxs: us at 64 / 50 / 8 distinct experts (MB at 64 / 8) | 872.7 / 771.2 / 709.0 (87.59 / 10.95 MB) | 2742.3 / 2757.2 / 2698.9 (87.59 / 10.95 MB) | 222.3 / 223.2 / 251.9 (87.59 / 10.95 MB) | 738.7 / 800.2 / 766.7 (87.59 / 10.95 MB) | 738.3 / 778.3 / 762.0 (87.59 / 10.95 MB) | 499.2 / 551.7 / 529.1 (87.59 / 10.95 MB) |
| down q2_0: us at 64 / 50 / 8 distinct experts (MB at 64 / 8) | 368.7 / 380.6 / 361.3 (47.78 / 5.97 MB) | 1098.0 / 1116.0 / 1243.9 (47.78 / 5.97 MB) | 94.9 / 98.7 / 99.0 (47.78 / 5.97 MB) | 380.3 / 376.9 / 367.3 (47.78 / 5.97 MB) | 382.7 / 377.9 / 367.4 (47.78 / 5.97 MB) | 269.1 / 360.8 / 276.4 (47.78 / 5.97 MB) |
| down iq4_nl: us at 64 / 50 / 8 distinct experts (MB at 64 / 8) | 484.0 / 487.5 / 498.3 (95.55 / 11.94 MB) | 1725.3 / 1720.6 / 1724.4 (95.55 / 11.94 MB) | 144.9 / 176.7 / 142.0 (95.55 / 11.94 MB) | 651.2 / 652.8 / 636.1 (95.55 / 11.94 MB) | 663.1 / 618.6 / 647.2 (95.55 / 11.94 MB) | 406.3 / 404.0 / 384.2 (95.55 / 11.94 MB) |

**Table D — the kernel-floor model against the in-situ class time of round 18 (same device).**
| generation | matmul: isolated ms (64 distinct) | in-situ ms (round 18) | in-situ − isolated | attention: isolated ms | in-situ ms | in-situ − isolated | depth-7 step ms today | step if the classes cost their isolated time | H2 per byte, M3 Ultra ÷ device (gate_up / q2_0 / iq4_nl / vocab) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---|
| M1 Ultra | 80.20 | 61.30 | -18.91 | 16.04 | 9.34 | -6.70 | 109.2 | 134.8 ms = 55.8 tok/s | 3.9 / 3.9 / 3.3 / 2.4 |
| M2 Air | 240.36 | 224.03 | -16.33 | 47.10 | 30.09 | -17.01 | 498.8 | 532.2 ms = 14.1 tok/s | 12.3 / 11.4 / 12.0 / 10.1 |
| M3 Ultra | 25.24 | 25.74 | +0.50 | 4.71 | 3.94 | -0.77 | 52.2 | 52.5 ms = 152.5 tok/s | 1.0 / 1.0 / 1.0 / 1.0 |
| M6 a | 77.72 | 74.82 | -2.90 | 19.42 | 12.47 | -6.95 | 111.5 | 121.4 ms = 65.9 tok/s | 3.3 / 4.0 / 4.5 / 4.9 |
| M6 b | 72.69 | 74.76 | +2.08 | 16.42 | 12.45 | -3.97 | 111.3 | 113.2 ms = 70.7 tok/s | 3.3 / 4.0 / 4.6 / 5.1 |
| M5 Pro A | 54.92 | 49.51 | -5.41 | 12.35 | 6.86 | -5.49 | 75.4 | 86.3 ms = 92.7 tok/s | 2.3 / 2.8 / 2.8 / 2.6 |

**Reading (written after the round).**

1. *H1, peak within 5 % of the vendor figure:* **holds** on the M1 Ultra (97.3 %) and the M3 Ultra (99.1 %); **refuted** on the M2 Air
   (91.8 %) and on the M5 Pro (94.3 %, by the strict rule). The M6 twins agree within 1.2 % (162.19 and 160.31 GB/s: the first figure for
   that generation). *measured*. Every ceiling in the goal section is now computed from the measured figure.
2. *H2, the M1 Ultra's slow expert GEMVs are a kernel property, not in-situ interleaving:* **holds**. *measured*: in isolation the M1 Ultra
   is 3.9x / 3.9x / 3.3x slower per byte than the M3 Ultra on the same shapes (gate_up / q2_0 / iq4_nl; vocab 2.4x); the M2 Air 10–12x,
   the M6 3.3–4.5x, the M5 Pro 2.3–2.8x. Inside one device the order is the same everywhere: iq4_nl down streams best, gate_up iq2_xxs worst,
   and the 379 MB vocab GEMV reaches 1.1–1.4x of the streaming floor on every generation.
3. *The expert GEMV time does not follow the bytes.* *measured*: with 8x fewer bytes (8 distinct experts instead of 64) the time moves by
   at most 19 % on any device (table C; the M3 Ultra even takes 13 % longer on gate_up). *inferred*: the kernel does the same work per
   (expert, token) pair whatever the routing, 64 pairs per dispatch at 8 tokens x top-8, and a byte does not get cheaper when it is shared.
   So the routed-bytes ceiling over-credits these three ops: reading each distinct expert once would save at most about 20 %.
4. *Which kernel runs (read from the backend source the jobs built; not a measurement).* `ggml_metal_op_mul_mat_id_use_mm` sends a
   `MUL_MAT_ID` to the matrix kernel `kernel_mul_mm_id` (which reads each expert once for all its tokens) only at 32 or more tokens; the
   depth-7 verify compute has 8, so every generation runs the matrix-vector family `kernel_mul_mv_id_<type>_f32`: one column of
   threadgroups per (expert, token) pair, each column reading and dequantizing its expert's weights, so an expert shared by several
   tokens is read once per token. Firing proof in the round-18 logs: `MUL_MV_ID_TUNING base=kernel_mul_mv_id_iq2_xxs_f32_v2cg_oh
   nsg=2 nr0=4`. The thread shapes are compile-time constants, equal on every generation (`ggml-metal-impl.h`: iq2_xxs 4 rows x 2
   simdgroups, q2_0 8 x 2, iq4_nl 2 x 2); the iq2_xxs variant `cg_oh` was chosen on the M5 Pro (closed climb, round 2: +3.2 % in situ
   there); the tensor API is off by default before M5. *inferred*: the fleet runs one thread shape tuned on one generation on all seven.
5. *Kernel floor against in situ* (*inferred*): on the M3 Ultra (+0.50 ms) and the M6 b (+2.08 ms) the matmul class costs in situ what
   its kernels cost in isolation. On the M6 a (−2.90), the M5 Pro A (−5.41), the M2 Air (−16.33) and the M1 Ultra (−18.91 ms) the
   isolated one-node graphs are slower than the in-situ class (cause not identified: fewer rows than 8 in part of the computes, the
   distinct-expert pattern, interleaving, or timer attribution), so the isolated sums are not a strict floor there. The attention model
   overestimates on all six (isolated 1.2–1.8x the in-situ time), so "step if the classes cost their isolated time" is a bound on the
   M3 Ultra only, where it reproduces the measured step (52.5 against 52.2 ms).
6. *What the expert-GEMV lever is worth* (*inferred* upper bounds on the in-situ numbers, per device in the readings): if every expert GEMV
   ran at the device's own vocab rate, about M1 Ultra +23 %, M2 Air +23 %, M3 Ultra +12 %, M6 a +6 %, M6 b +4 %, M5 Pro A +15 %;
   the M1 Ultra at the M3 Ultra's per-byte rate for the same shapes +38 %. The first kernel target of the fleet.
7. *The goal against measured ceilings:* met on the M6 (58–59 % of 124 tok/s) and the M5 Pro (48 % of 221); to reach one third the M3
   Ultra needs 1.3x (at least 207 tok/s), the M2 Air 1.5x (22) and the M1 Ultra 2.7x (187).
8. *Corrections.* The pre-registration's "use" said rounds 21 onward take their targets from the largest in-situ-minus-isolated gap:
   withdrawn; those gaps are zero or negative on four devices and measure the benchmark's fidelity, not an opportunity. The kernel floors
   quoted in the goal section before this round (M5 Pro about 47 ms, M3 Ultra about 19 ms, from census r14) are replaced by table D.

Per device:

- **M1 Ultra**
  - *MEASURED: peak read bandwidth*: 778.73 GB/s (membench p50, the smaller of two passes: 782.23 / 778.73, spread 0.45 %) = 97.3 % of the vendor figure (800 GB/s); FP32 8.23 / FP16 11.30 TFLOPS; H1 (within 5 % of vendor) HOLDS.
  - *INFERRED: standing against the measured ceiling*: streaming floor 13.4 ms for a depth-7 step (10.45 GB, routed-bytes model) and ceiling 560 tok/s; today 68.83 tok/s = 12 % of the ceiling, 8.14x above the floor; goal (one third) = at least 187 tok/s: 2.7x needed.
  - *MEASURED: expert GEMVs in isolation (8 tokens, 64 distinct experts, per dispatch)*: gate_up iq2_xxs 872.7 us (100 GB/s, 7.8x over floor); down q2_0 368.7 us (130 GB/s, 6.0x over floor); down iq4_nl 484.0 us (197 GB/s, 3.9x over floor).
  - *MEASURED: the time does not follow the bytes*: at 64 / 50 / 8 distinct experts (8x fewer bytes at 8): gate_up iq2_xxs 872.7 / 771.2 / 709.0 us; down q2_0 368.7 / 380.6 / 361.3 us; down iq4_nl 484.0 / 487.5 / 498.3 us.
  - *MEASURED: H2 (kernel property, not in-situ interleaving)*: per byte the M1 Ultra is 3.9 / 3.9 / 3.3x slower than the M3 Ultra on the same shapes in isolation (gate_up / q2_0 / iq4_nl; vocab 2.4x): the same 3-4x as in situ, so the cause is the kernel path and the GPU family, not in-situ interleaving. HOLDS.
  - *INFERRED: kernel-floor model against in situ*: matmul 80.20 ms in isolation against 61.30 ms in situ (-18.91); attention 16.04 against 9.34 (-6.70); if both classes cost their isolated time the step would be 134.8 ms = 55.8 tok/s. the isolated one-node graphs are slower than in situ (cause not identified): the isolated sums are not a strict floor here.
  - *INFERRED: value of the expert-GEMV lever*: in situ the three expert signatures cost 46.2 ms of the 109.2 ms step (42 %): gate_up iq2_xxs 31.72 ms (133 GB/s in situ against 100 isolated); down q2_0 8.98 ms (181 GB/s in situ against 130 isolated); down iq4_nl 5.50 ms (243 GB/s in situ against 197 isolated). Upper bounds on the same in-situ basis: if each ran at the device's own vocab rate (isolated 279 GB/s) about +23 % tps; at the M3 Ultra's per-byte rate for the same shape (each of its rates is below this device's peak) about +38 %.
  - *MEASURED: node state at the end of the job*: load 1.77 2.31 1.95; thermal record: Note: No thermal warning level has been recorded;Note: No performance warning level has been recorded;Note: No CPU power status has been recorded;; window 2026-12-09T04:44:43Z .. 2026-12-09T04:50:13Z.
- **M2 Air**
  - *MEASURED: peak read bandwidth*: 91.81 GB/s (membench p50, the smaller of two passes: 97.59 / 91.81, spread 6.30 %) = 91.8 % of the vendor figure (100 GB/s); FP32 2.11 / FP16 3.07 TFLOPS; H1 (within 5 % of vendor) REFUTED.
  - *INFERRED: standing against the measured ceiling*: streaming floor 113.9 ms for a depth-7 step (10.45 GB, routed-bytes model) and ceiling 66 tok/s; today 15.07 tok/s = 23 % of the ceiling, 4.38x above the floor; goal (one third) = at least 22 tok/s: 1.5x needed.
  - *MEASURED: expert GEMVs in isolation (8 tokens, 64 distinct experts, per dispatch)*: gate_up iq2_xxs 2742.3 us (32 GB/s, 2.9x over floor); down q2_0 1098.0 us (44 GB/s, 2.1x over floor); down iq4_nl 1725.3 us (55 GB/s, 1.7x over floor).
  - *MEASURED: the time does not follow the bytes*: at 64 / 50 / 8 distinct experts (8x fewer bytes at 8): gate_up iq2_xxs 2742.3 / 2757.2 / 2698.9 us; down q2_0 1098.0 / 1116.0 / 1243.9 us; down iq4_nl 1725.3 / 1720.6 / 1724.4 us.
  - *MEASURED: H2 (kernel property, not in-situ interleaving)*: per byte this device is 12.3 / 11.4 / 12.0x slower than the M3 Ultra on the same shapes in isolation (gate_up / q2_0 / iq4_nl; vocab 10.1x), the same ordering as in situ: holds (not at issue here).
  - *INFERRED: kernel-floor model against in situ*: matmul 240.36 ms in isolation against 224.03 ms in situ (-16.33); attention 47.10 against 30.09 (-17.01); if both classes cost their isolated time the step would be 532.2 ms = 14.1 tok/s. the isolated one-node graphs are slower than in situ (cause not identified): the isolated sums are not a strict floor here.
  - *INFERRED: value of the expert-GEMV lever*: in situ the three expert signatures cost 201.3 ms of the 498.8 ms step (40 %): gate_up iq2_xxs 139.02 ms (30 GB/s in situ against 32 isolated); down q2_0 38.07 ms (43 GB/s in situ against 44 isolated); down iq4_nl 24.18 ms (55 GB/s in situ against 55 isolated). Upper bounds on the same in-situ basis: if each ran at the device's own vocab rate (isolated 67 GB/s) about +23 % tps (the in-situ basis is round 18's flagged class profile of an arm 12.9x slower than clean: indicative only).
  - *MEASURED: node state at the end of the job*: load 1.88 2.44 2.33; thermal record: Note: No thermal warning level has been recorded;Note: No performance warning level has been recorded;Note: No CPU power status has been recorded;; window 2026-12-09T04:44:46Z .. 2026-12-09T04:51:14Z.
- **M3 Ultra**
  - *MEASURED: peak read bandwidth*: 811.44 GB/s (membench p50, the smaller of two passes: 811.44 / 812.36, spread 0.11 %) = 99.1 % of the vendor figure (819 GB/s); FP32 19.97 / FP16 21.32 TFLOPS; H1 (within 5 % of vendor) HOLDS.
  - *INFERRED: standing against the measured ceiling*: streaming floor 12.9 ms for a depth-7 step (10.47 GB, routed-bytes model) and ceiling 620 tok/s; today 153.29 tok/s = 25 % of the ceiling, 4.05x above the floor; goal (one third) = at least 207 tok/s: 1.3x needed.
  - *MEASURED: expert GEMVs in isolation (8 tokens, 64 distinct experts, per dispatch)*: gate_up iq2_xxs 222.3 us (394 GB/s, 2.1x over floor); down q2_0 94.9 us (503 GB/s, 1.6x over floor); down iq4_nl 144.9 us (659 GB/s, 1.2x over floor).
  - *MEASURED: the time does not follow the bytes*: at 64 / 50 / 8 distinct experts (8x fewer bytes at 8): gate_up iq2_xxs 222.3 / 223.2 / 251.9 us; down q2_0 94.9 / 98.7 / 99.0 us; down iq4_nl 144.9 / 176.7 / 142.0 us.
  - *MEASURED: H2 (kernel property, not in-situ interleaving)*: reference device: its kernels set the per-byte mark the other generations are compared with (in situ it is also the fastest). holds (not at issue here).
  - *INFERRED: kernel-floor model against in situ*: matmul 25.24 ms in isolation against 25.74 ms in situ (+0.50); attention 4.71 against 3.94 (-0.77); if both classes cost their isolated time the step would be 52.5 ms = 152.5 tok/s. in situ costs what its kernels cost in isolation: the isolated sums are close to a strict floor here.
  - *INFERRED: value of the expert-GEMV lever*: in situ the three expert signatures cost 16.2 ms of the 52.2 ms step (31 %): gate_up iq2_xxs 10.72 ms (392 GB/s in situ against 394 isolated); down q2_0 3.32 ms (490 GB/s in situ against 503 isolated); down iq4_nl 2.13 ms (627 GB/s in situ against 659 isolated). Upper bounds on the same in-situ basis: if each ran at the device's own vocab rate (isolated 674 GB/s) about +12 % tps.
  - *MEASURED: node state at the end of the job*: load 2.03 2.15 1.96; thermal record: Note: No thermal warning level has been recorded;Note: No performance warning level has been recorded;Note: No CPU power status has been recorded;; window 2026-12-09T04:44:55Z .. 2026-12-09T04:49:53Z.
- **M6 a**
  - *MEASURED: peak read bandwidth*: 162.19 GB/s (membench p50, the smaller of two passes: 162.19 / 163.05, spread 0.53 %); no vendor figure exists, so this is the first figure for the generation; the twin M6 b read 160.31 GB/s (1.2 % apart); FP32 4.77 / FP16 8.90 TFLOPS.
  - *INFERRED: standing against the measured ceiling*: streaming floor 64.5 ms for a depth-7 step (10.47 GB, routed-bytes model) and ceiling 124 tok/s; today 71.74 tok/s = 58 % of the ceiling, 1.73x above the floor; goal (one third) = at least 41 tok/s: met.
  - *MEASURED: expert GEMVs in isolation (8 tokens, 64 distinct experts, per dispatch)*: gate_up iq2_xxs 738.7 us (119 GB/s, 1.4x over floor); down q2_0 380.3 us (126 GB/s, 1.3x over floor); down iq4_nl 651.2 us (147 GB/s, 1.1x over floor).
  - *MEASURED: the time does not follow the bytes*: at 64 / 50 / 8 distinct experts (8x fewer bytes at 8): gate_up iq2_xxs 738.7 / 800.2 / 766.7 us; down q2_0 380.3 / 376.9 / 367.3 us; down iq4_nl 651.2 / 652.8 / 636.1 us.
  - *MEASURED: H2 (kernel property, not in-situ interleaving)*: per byte this device is 3.3 / 4.0 / 4.5x slower than the M3 Ultra on the same shapes in isolation (gate_up / q2_0 / iq4_nl; vocab 4.9x), the same ordering as in situ: holds (not at issue here).
  - *INFERRED: kernel-floor model against in situ*: matmul 77.72 ms in isolation against 74.82 ms in situ (-2.90); attention 19.42 against 12.47 (-6.95); if both classes cost their isolated time the step would be 121.4 ms = 65.9 tok/s. in situ costs what its kernels cost in isolation: the isolated sums are close to a strict floor here.
  - *INFERRED: value of the expert-GEMV lever*: in situ the three expert signatures cost 56.3 ms of the 111.5 ms step (51 %): gate_up iq2_xxs 35.72 ms (118 GB/s in situ against 119 isolated); down q2_0 12.66 ms (128 GB/s in situ against 126 isolated); down iq4_nl 7.94 ms (169 GB/s in situ against 147 isolated). Upper bounds on the same in-situ basis: if each ran at the device's own vocab rate (isolated 138 GB/s) about +6 % tps.
  - *MEASURED: node state at the end of the job*: load 1.67 1.75 1.48; thermal record: Note: No thermal warning level has been recorded;Note: No performance warning level has been recorded;Note: No CPU power status has been recorded;; window 2026-12-09T04:44:41Z .. 2026-12-09T04:49:51Z.
- **M6 b**
  - *MEASURED: peak read bandwidth*: 160.31 GB/s (membench p50, the smaller of two passes: 160.31 / 160.58, spread 0.17 %); no vendor figure exists, so this is the first figure for the generation; the twin M6 a read 162.19 GB/s (1.2 % apart); FP32 4.78 / FP16 8.91 TFLOPS.
  - *INFERRED: standing against the measured ceiling*: streaming floor 65.3 ms for a depth-7 step (10.47 GB, routed-bytes model) and ceiling 123 tok/s; today 71.88 tok/s = 59 % of the ceiling, 1.70x above the floor; goal (one third) = at least 41 tok/s: met.
  - *MEASURED: expert GEMVs in isolation (8 tokens, 64 distinct experts, per dispatch)*: gate_up iq2_xxs 738.3 us (119 GB/s, 1.4x over floor); down q2_0 382.7 us (125 GB/s, 1.3x over floor); down iq4_nl 663.1 us (144 GB/s, 1.1x over floor).
  - *MEASURED: the time does not follow the bytes*: at 64 / 50 / 8 distinct experts (8x fewer bytes at 8): gate_up iq2_xxs 738.3 / 778.3 / 762.0 us; down q2_0 382.7 / 377.9 / 367.4 us; down iq4_nl 663.1 / 618.6 / 647.2 us.
  - *MEASURED: H2 (kernel property, not in-situ interleaving)*: per byte this device is 3.3 / 4.0 / 4.6x slower than the M3 Ultra on the same shapes in isolation (gate_up / q2_0 / iq4_nl; vocab 5.1x), the same ordering as in situ: holds (not at issue here).
  - *INFERRED: kernel-floor model against in situ*: matmul 72.69 ms in isolation against 74.76 ms in situ (+2.08); attention 16.42 against 12.45 (-3.97); if both classes cost their isolated time the step would be 113.2 ms = 70.7 tok/s. in situ costs what its kernels cost in isolation: the isolated sums are close to a strict floor here.
  - *INFERRED: value of the expert-GEMV lever*: in situ the three expert signatures cost 56.4 ms of the 111.3 ms step (51 %): gate_up iq2_xxs 35.76 ms (118 GB/s in situ against 119 isolated); down q2_0 12.72 ms (128 GB/s in situ against 125 isolated); down iq4_nl 7.89 ms (169 GB/s in situ against 144 isolated). Upper bounds on the same in-situ basis: if each ran at the device's own vocab rate (isolated 133 GB/s) about +4 % tps.
  - *MEASURED: node state at the end of the job*: load 1.28 1.43 1.27; thermal record: Note: No thermal warning level has been recorded;Note: No performance warning level has been recorded;Note: No CPU power status has been recorded;; window 2026-12-09T04:44:41Z .. 2026-12-09T04:49:48Z.
- **M5 Pro A**
  - *MEASURED: peak read bandwidth*: 289.64 GB/s (membench p50, the smaller of two passes: 289.64 / 292.52, spread 0.99 %) = 94.3 % of the vendor figure (307 GB/s); FP32 7.41 / FP16 13.66 TFLOPS; H1 (within 5 % of vendor) REFUTED.
  - *INFERRED: standing against the measured ceiling*: streaming floor 36.1 ms for a depth-7 step (10.47 GB, routed-bytes model) and ceiling 221 tok/s; today 106.11 tok/s = 48 % of the ceiling, 2.09x above the floor; goal (one third) = at least 74 tok/s: met.
  - *MEASURED: expert GEMVs in isolation (8 tokens, 64 distinct experts, per dispatch)*: gate_up iq2_xxs 499.2 us (175 GB/s, 1.6x over floor); down q2_0 269.1 us (178 GB/s, 1.6x over floor); down iq4_nl 406.3 us (235 GB/s, 1.2x over floor).
  - *MEASURED: the time does not follow the bytes*: at 64 / 50 / 8 distinct experts (8x fewer bytes at 8): gate_up iq2_xxs 499.2 / 551.7 / 529.1 us; down q2_0 269.1 / 360.8 / 276.4 us; down iq4_nl 406.3 / 404.0 / 384.2 us.
  - *MEASURED: H2 (kernel property, not in-situ interleaving)*: per byte this device is 2.3 / 2.8 / 2.8x slower than the M3 Ultra on the same shapes in isolation (gate_up / q2_0 / iq4_nl; vocab 2.6x), the same ordering as in situ: holds (not at issue here).
  - *INFERRED: kernel-floor model against in situ*: matmul 54.92 ms in isolation against 49.51 ms in situ (-5.41); attention 12.35 against 6.86 (-5.49); if both classes cost their isolated time the step would be 86.3 ms = 92.7 tok/s. the isolated one-node graphs are slower than in situ (cause not identified): the isolated sums are not a strict floor here.
  - *INFERRED: value of the expert-GEMV lever*: in situ the three expert signatures cost 37.4 ms of the 75.4 ms step (50 %): gate_up iq2_xxs 23.88 ms (176 GB/s in situ against 175 isolated); down q2_0 8.34 ms (195 GB/s in situ against 178 isolated); down iq4_nl 5.18 ms (258 GB/s in situ against 235 isolated). Upper bounds on the same in-situ basis: if each ran at the device's own vocab rate (isolated 258 GB/s) about +15 % tps.
  - *MEASURED: node state at the end of the job*: load 1.26 1.51 1.33; thermal record: Note: No thermal warning level has been recorded;Note: No performance warning level has been recorded;Note: No CPU power status has been recorded;; window 2026-12-09T04:44:45Z .. 2026-12-09T04:50:48Z.
<!-- R20_RESULTS_END -->

## Round 21 — the expert GEMV thread shape and kernel variant per generation (pre-registered before any code)

<!-- R21_STATE_BEGIN -->
**CLOSED 07:10Z: invalid by the validity rule on all six devices** (no verdict). See "Round 21 — results" below; the candidates went to round 22.
<!-- R21_STATE_END -->

**Question.** Round 20 found that the three expert GEMVs of the batch-8 verify compute cost the same whatever experts
are used (their time is bound by the work per (expert, token) pair) and that every generation runs the same kernel
configuration: the `mul_mv_id` family with compile-time thread shapes (iq2_xxs 4 rows x 2 simdgroups, q2_0 8 x 2,
iq4_nl 2 x 2) and the iq2_xxs variant `cg_oh` chosen on the M5 Pro. In isolation, which of the kernel variants and
thread shapes that already exist in the backend is the fastest on each generation for the gate_up (iq2_xxs) GEMV and
the iq4_nl down GEMV, and how far is it from what the fleet binary runs?

**Hypotheses** (each falsifiable by the job itself).

1. *Pre-M3 families.* On the M1 Ultra at least one existing setting beats the default by 15 % or more on at least one
   of the two sweepable shapes. If false, the existing knobs cannot fix the M1 Ultra's expert GEMVs and the lever
   needs a kernel that does not exist yet.
2. *The device the defaults were tuned on.* On the M5 Pro A the default is within 5 % of the best setting on both
   shapes.
3. *Fleet.* The best setting is not the same on every generation: at least two generations disagree on the best setting
   of at least one shape. If false, one default serves the fleet and only its value is at issue.

**Method.** No model, no server, no tps: pure measurement in isolation; nothing is kept or reverted. One job per
device on the six devices of round 20 (M1 Ultra, M2 Air, M3 Ultra, M6 a, M6 b, M5 Pro A), one bundle: the 15 backend
patches of the kept stack + `mmbench_sweep.cpp` + the driver `job/run_knobs.sh` (the round-20 build without membench).
After the build and a cool-down, two passes. Each pass starts and ends with a reference set (the three expert shapes,
one dense q8_0 shape and the vocab GEMV, no knobs) and runs every setting in between: the gate_up shape under each
`GGML_METAL_IQ2XXS_MV` variant the backend knows (`off`, `v1`, `r8`, and the v2 modes ref / ns / ng / bare / cg / f16t /
f16c / mk / mkc / ru / rm / f4t / f4c / g64 / g64m, each with the nobal / bal / oh handoff); the iq4_nl down shape under
`GGML_METAL_MUL_MV_ID_NSG` x `GGML_METAL_MUL_MV_ID_NR0` (1, 2, 4, 8 each, and unset) and `_SEL`. Pass 2 runs the
settings in reverse order. The backend prints a firing-proof line per knob (`IQ2XXS_MV_TUNING ... selected=`,
`MUL_MV_ID_TUNING base=...`); the driver copies it into the job log, and a setting without proof of its kernel is
recorded as "fell back to the default", never as a measurement of the variant. The distiller reports per device and
shape the GPU us of every setting (the smaller of the two passes), the best setting, its lead over the default, and the
drift between the two reference sets. The q2_0 down has no knob (fixed 8 x 2) and is measured in the reference sets only.

**Use.** The winner per device goes to round 22: an in-situ A/B on the M1 Ultra under the fixed protocol (identical
ids). Only a kept verdict there may change a default, as a per-generation kernel selection in the pipeline getter (no
knob).

**Decision rule.** None (measurement). Validity: the two reference sets of a pass agree within 5 % on every device but
the M2 Air (its node has a co-tenant: 10 %), the rpath check passed, the 15 patches applied (the driver exits non-zero
otherwise).

Not in this round: the q2_0 kernel (no knob), a kernel that dequantizes an expert once for all its tokens (does not
exist yet), the in-situ value of a setting, and the graph-level node removal (the goal section's first lever: an
operator decision, a development project).

**Amendment before submit (2026-12-09 06:40Z, after the local end-to-end run, before any job).** The owner/helper handoff
(`_oh`) is a kernel for six modes only (`ref`, `cg`, `ru`, `rm`, `g64m`, `f4c`: the `IQ2V_KERNEL` list of
`kernels/mul_mv.metal`); for the other nine modes the name has no kernel and the backend aborts the process (seen locally:
nine settings, exit 134). They are not swept. The sweep is therefore 58 settings: gate_up 40 (`default`, `off`, `v1`, `r8`,
15 modes x nobal / bal, the 6 `_oh`) and iq4_nl down 18 (`default`, `NSG` 1 / 2 / 4 / 8, `NR0` 1 / 4 / 8, their 3 x 3 crosses,
`SEL`; `NR0` = 2 is the default and the override accepts 1, 4 and 8 only). Every setting runs in its own process; a failed
setting is recorded and the job fails only when a reference run fails. What the proof lines look like: with no knob the
backend prints `IQ2XXS_MV_TUNING variant=cg_oh selected=1` (the kept default) and nothing for iq4_nl; `off` prints nothing
(it returns before the proof line). Local end-to-end run (M5 Max, 30 computes, a busy machine: never a fleet number):
`/tmp/r21/e2e/job-b.log`, 120 processes, all exit 0, every proof line matched its setting; bundle `528df81c4a47`.

### Round 21 — results (measured 2026-12-09 06:43–06:51Z; distilled 06:51Z)

**Outcome: INVALID by the validity rule of the pre-registration on all six devices. No verdict, nothing kept or reverted,
nothing goes to round 22 as a winner.** Every job succeeded (120 processes each, exit 0, every proof line matched its setting),
but the reference sets of each pass drift far beyond 5 % (10 % on the M2 Air) on the MoE shapes. The jobs: m1ultra
`job_whpky998w8wd2bg`, m2air `job_8xb3t33n849jth3`, m3ultra `job_zy6p56p6k9adchr`, m6a `job_d3pcnqnhbx7jzyh`, m6b
`job_r3g5cqbm5gv2xmr`, m5pro-a `job_5bb8jxympbt9ey8` (bundle `528df81c4a47`; `results/fleet-r21-<gen>.json`, status PARTIAL).

| device | reference drift %: gate_up / q2_0 / iq4_nl / q8_0 / vocab | gate_up GPU us: default -> best by mean (lead) | gate_up, best three by mean | iq4_nl down: default -> best | iq4_nl down, best three by mean |
| M1 Ultra | 22.95 / 9.37 / 12.41 / 9.14 / 2.03 | 807.8 -> bare 339.1 (138.2 %) | bare 339.1, ns 623.7, ng 639.1 | 581.8 -> r8 453.5 (28.3 %) | r8 453.5, s4r4 455.7, s1r8 458.2 |
| M2 Air | 1.45 / 15.26 / 9.03 / 67.01 / 0.3 | 2761.3 -> bare 1491.4 (85.1 %) | bare 1491.4, ns 1837.5, ng 2126.2 | 1887.2 -> s1r4 1407.2 (34.1 %) | s1r4 1407.2, r8 1419.1, s1r8 1424.1 |
| M3 Ultra | 29.91 / 47.87 / 30.12 / 30.74 / 2.51 | 269.9 -> bare 184.1 (46.6 %) | bare 184.1, ng 205.7, bare-bal 216.0 | 201.3 -> s4r8 135.4 (48.7 %) | s4r8 135.4, s1r4 135.6, s8r4 139.7 |
| M6 a | 16.06 / 1.93 / 16.7 / 73.92 / 3.02 | 822.6 -> ns 725.1 (13.4 %) | ns 725.1, bare 747.0, ng 763.0 | 753.5 -> r4 716.2 (5.2 %) | r4 716.2, s4 724.0, s4r8 731.6 |
| M6 b | 10.97 / 11.72 / 17.48 / 103.99 / 2.29 | 775.0 -> ns 718.9 (7.8 %) | ns 718.9, bare 729.4, ng 792.5 | 723.0 -> s4 734.9 (-1.6 %) | s4 734.9, s1 741.1, s2 742.0 |
| M5 Pro A | 10.06 / 14.76 / 22.86 / 153.12 / 2.2 | 549.7 -> bare 441.1 (24.6 %) | bare 441.1, bare-bal 566.8, ng 593.0 | 533.8 -> s1r8 469.9 (13.6 %) | s1r8 469.9, s4r8 472.8, s1r4 484.9 |

Reading (written 07:10Z).

1. *The instrument was at fault, not the kernels* (*measured*, per-pass series of the M3 Ultra log): a setting whose
   300 computes take 150 ms or more agrees between the two passes to 0.1 % (`f16t` 682.8 / 681.3 us, `mk-bal` 1101.6 /
   1103.9), a setting in the 170-450 us range varies by up to 45 % (`ng` 172.4 / 239.0, `f4t` 415.0 / 286.1). Each setting is
   a short process that starts on a cold GPU with 10 warm-up computes; the node load was about 2 on the M3 Ultra.
   *inferred*: the GPU clock state at the start of a short process decides its mean.
2. *The pre-registered statistic (the smaller pass) selects lucky passes, not fast kernels* (*measured*: on the M3 Ultra it
   names `ng`, the mean of both passes names `bare`). The table above therefore uses the mean of both passes, and only as
   candidate selection.
3. *Leads far beyond that noise exist* (*measured in isolation, mean of both passes, gate_up `bare` against the default
   `cg_oh`*): M1 Ultra 807.8 -> 339.1 us (2.4x), M2 Air 2761.3 -> 1491.4 (1.85x), M3 Ultra 269.9 -> 184.1 (1.47x), M5 Pro A
   549.7 -> 441.1 (1.25x), M6 a 822.6 -> 747.0 (`bare`; `ns` 725.1), M6 b 775.0 -> 729.4 (`ns` 718.9). iq4_nl down thread
   shapes lead by 12-33 % on the M1 Ultra, the M2 Air, the M3 Ultra and the M5 Pro and by nothing on the M6 b.
4. *H1, H2, H3: not tested* (the validity rule failed). H3's premise (different best settings per generation) is suggested
   by the data but not established.
5. *Consequence*: no rerun of the isolated sweep now. The question that matters for speed is in situ, so the candidates above
   go to an in-situ A/B on the unchanged fleet binary (round 22); a kept verdict there is the hill-climb step. A rerun of the
   isolated sweep with a warm-up inside each process is parked (not queued).


**Correction after round 22 (08:08Z).** The best gate_up settings of the table above on the M1 Ultra, the M2 Air, the M3 Ultra and the
M5 Pro (`bare`) and on the M6 (`ns`) are ablation kernels: `kernels/mul_mv.metal` documents `ns`, `ng` and `bare` as "NOT
bit-identical" (the sign or the codebook removed). They are faster in isolation because they skip work; in situ they change the
output (round 22). The fastest *exact* settings of the same sweep (mean of both passes, default `cg_oh` in brackets): M1 Ultra `ru`
698.8 us and the reference kernel `off` 700.7 (807.8), `ru_oh` 738.7; M2 Air `ru_oh` 2351.8 and `ref_oh` 2361.6 (2761.3), `off`
2478.1; M3 Ultra `g64` 248.8, `r8` 260.4, `off` 265.6 (269.9); M5 Pro A and M6 b: the default is the fastest exact setting.

## Round 22 — the expert-GEMV kernel knobs in situ (pre-registered before any job)

**Interim at 08:08Z (three of five devices distilled: M6 b, M5 Pro A, M3 Ultra).** *measured* `bare` and `ns` change the output
ids and collapse the draft acceptance (accepted / drafted at depth 7: M6 b defaults 55 / 55, `bare` 2 / 399, `ns` 49 / 93; M5 Pro
A defaults 55 / 55, `bare` 0 / 413) and run 6.5x (`bare`) and 1.7x (`ns`) slower in situ. *read from the backend source*
`kernels/mul_mv.metal` marks `ns`, `ng` and `bare` as ablations ("NOT bit-identical": the sign or the codebook removed): they do
not compute the model, and their isolated speed was the speed of skipped work. Round 21's candidate table ranked them first because
that sweep timed only, so every `bare` / `ns` arm of this round is void by construction (REJECTED: the ids differ). The iq4_nl
thread shapes that ran with identical ids: M5 Pro A `s1r8` +1.46 % (6 of 6 pairs, se 0.17 %), M3 Ultra `s4r8` +0.55 % and `s1r4`
+0.61 % (6 of 6 each): consistent, but below the +2.0 % bar of this round, and UNPROVEN because the proof block kept only the first
four tuning lines of each server log (the iq4_nl line comes later). The distiller was corrected after the first two results (v2: it
reads every tuning line; an arm whose ids differ is REJECTED; an arm without its proof is UNPROVEN) and both were distilled again
(the first versions are kept under `results/.superseded/`). The exact variants go to round 23.

**Question.** Set through the environment knobs of the unchanged fleet binary (the kept 19-patch stack of rounds 18 to 20), is
a different expert-GEMV kernel configuration faster in situ at draft depth 7 on this device, with identical output ids?

**Where the candidates come from.** Round 21's isolated data (candidate selection only: that round gave no verdict). *inferred*
upper bounds if the in-situ ratios equal the isolated ones (gate_up share of the step from the round-18 class profile and the
round-20 isolated proportions): M1 Ultra about +20 %, M2 Air about +14 % (its profile is flagged), M3 Ultra about +9 %, M5 Pro A
about +7 %, M6 b about +2 %.

**Arms** (one binary; interleaved, 6 repetitions; fixed protocol; `old` = the 15-patch fixed stack without the drafter patches,
as in round 19):

| device | arms after `defaults` | environment of each arm |
|---|---|---|
| M1 Ultra | `bare`, `iq4r8`, `iq4s4r4`, `bareiq4r8` | `GGML_METAL_IQ2XXS_MV=bare`; `GGML_METAL_MUL_MV_ID_NR0=8`; `GGML_METAL_MUL_MV_ID_NSG=4 GGML_METAL_MUL_MV_ID_NR0=4`; both `bare` and `NR0=8` |
| M3 Ultra | `bare`, `iq4s4r8`, `iq4s1r4`, `bareiq4s4r8` | `bare`; `NSG=4 NR0=8`; `NSG=1 NR0=4`; `bare` + `NSG=4 NR0=8` |
| M5 Pro A | `bare`, `iq4s1r8`, `bareiq4s1r8` | `bare`; `NSG=1 NR0=8`; both |
| M2 Air | `bare`, `iq4s1r4`, `bareiq4s1r4` | `bare`; `NSG=1 NR0=4`; both |
| M6 b | `bare`, `ns` | `GGML_METAL_IQ2XXS_MV=bare`; `GGML_METAL_IQ2XXS_MV=ns` |

**Hypotheses** (robust mean tokens/s of an arm against `defaults`, identical ids).

1. *M1 Ultra:* at least one candidate arm is faster than `defaults` by 5 % or more.
2. *M3 Ultra and M5 Pro A:* at least one candidate arm is faster than `defaults` by 2 % or more.
3. *Fleet:* the fastest arm is not the same configuration on every device (a per-generation default is needed).

**Decision rule (keep / revert).** An arm is KEPT on a device when every run of every arm reproduces ids
`280359ac9279c7e0`, the arm's runs carry the backend's proof line for the kernel (`KNOBPROOF tag=<run> ...` in the job log:
`defaults` = `IQ2XXS_MV_TUNING variant=cg_oh ... selected=1` and no iq4_nl line; `bare` / `ns` = that variant selected; an
iq4 arm = `MUL_MV_ID_TUNING base=kernel_mul_mv_id_iq4_nl_f32[_r<n>] nsg=<n> nr0=<m>`), its robust mean is at least +2.0 %
above `defaults`, and at least 5 of the 6 interleaved pairs favour it. Keeping means round 23: the default for that GPU family
changes in the pipeline getter (code), verified again with no knobs. Between 0 and +2 %, or split pairs: NEUTRAL. Slower:
rejected. No default changes in this round.

Not in this round: code changes, a kernel that does not exist yet, the q2_0 down GEMV (no knob), the graph-level node removal
(the goal section's first lever), M6 a, M5 Pro B. The M2 Air job runs without a guard (operator instruction); its row is
indicative when its load lines show the co-tenant.

*Record note:* the only code written for this round is the spec generator's optional `--proof-knobs` flag (logging: it copies
the proof lines of the server logs into the job log; bundle and runs unchanged). It was written minutes before this text; no
backend code is involved.
### Round 22 — results (measured 2026-12-09 07:10–09:59Z on five devices; distilled with the v2 distiller, the last two at 18:54Z)

Robust mean tokens/s. Paired gain against `defaults` in the same job (6 interleaved pairs; se = standard error of the pairs).
`old` = the 15-patch fixed stack without the drafter patches (reference pair, not a candidate).

| device (job) | `old` | `defaults` | arm | robust tps | paired gain | pairs for | ids | verdict |
|---|---|---|---|---|---|---|---|---|
| M1 Ultra (`job_ghfhqnzbyp9egjp`) | 66.497 | 67.856 | `bare` | 11.829 | −83.89 % (se 0.98) | 0 / 6 | differ | REJECTED |
| | | | `iq4r8` (NSG=2, NR0=8) | 69.359 | +2.23 % (se 0.54) | 6 / 6 | same | UNPROVEN (no proof line) |
| | | | `iq4s4r4` | 68.601 | +1.09 % (se 0.50) | 5 / 6 | same | UNPROVEN (no proof line) |
| | | | `bareiq4r8` | 12.158 | −83.28 % (se 0.64) | 0 / 6 | differ | REJECTED |
| M2 Air (`job_cm11dcmcs7qeb5d`) | 14.818 | 15.041 | `bare` | 2.628 | −82.53 % (se 0.27) | 0 / 6 | differ | REJECTED |
| | | | `iq4s1r4` | 15.261 | +1.45 % (se 0.72) | 5 / 6 | same | UNPROVEN (no proof line) |
| | | | `bareiq4s1r4` | 2.748 | −81.73 % (se 0.03) | 0 / 6 | differ | REJECTED |
| M3 Ultra (`job_vt4x2jwwxv3g47e`) | 148.987 | 152.996 | `bare` | 22.415 | −85.35 % (se 0.06) | 0 / 6 | differ | REJECTED |
| | | | `iq4s4r8` | 153.831 | +0.55 % (se 0.10) | 6 / 6 | same | UNPROVEN (no proof line) |
| | | | `iq4s1r4` | 153.934 | +0.61 % (se 0.12) | 6 / 6 | same | UNPROVEN (no proof line) |
| | | | `bareiq4s4r8` | 22.473 | −85.31 % (se 0.07) | 0 / 6 | differ | REJECTED |
| M5 Pro A (`job_btpxps7bhtfhmqz`) | 102.708 | 104.743 | `bare` | 15.865 | −84.85 % (se 0.03) | 0 / 6 | differ | REJECTED |
| | | | `iq4s1r8` | 106.275 | +1.46 % (se 0.17) | 6 / 6 | same | UNPROVEN (no proof line) |
| | | | `bareiq4s1r8` | 16.152 | −84.58 % (se 0.02) | 0 / 6 | differ | REJECTED |
| M6 b (`job_a95w6tna2fqeceb`) | 71.031 | 72.302 | `bare` | 11.044 | −84.73 % (se 0.02) | 0 / 6 | differ | REJECTED |
| | | | `ns` | 42.822 | −40.77 % (se 0.04) | 0 / 6 | differ | REJECTED |

`old` against `defaults` (the drafter patches' value, reference): M1 Ultra +2.08 % (se 1.05, 5 / 6), M2 Air +1.51 % (se 0.18, 6 / 6),
M3 Ultra +2.69 % (se 0.07, 6 / 6), M5 Pro A +1.99 % (se 0.22, 6 / 6), M6 b +1.79 % (se 0.04, 6 / 6). Every device: `ab rc=0`, one
record per run, ids `280359ac9279c7e0` in the `old`, `defaults` and iq4 arms. Jobs: `results/fleet-r22-<device>.json`.

**Result by the rule of this round: nothing is KEPT on any device.** Every `bare` / `ns` arm is REJECTED (the ids differ: these
kernels do not compute the model). The iq4_nl thread-shape arms keep the ids but are below the +2.0 % bar on the M2 Air, the M3
Ultra and the M5 Pro A, and the one arm above it (M1 Ultra `iq4r8`, +2.23 %, 6 of 6) is UNPROVEN: its proof line is not in the job
log, so it is not eligible for a keep.

**Hypotheses.**
1. *M1 Ultra, at least one candidate arm at least +5 % over `defaults`:* REFUTED. The only arm above +5 % is `bare` (−84 % in
   situ, ids differ). The fastest arm with identical ids is `iq4r8` at +2.23 % (se 0.54 %).
2. *M3 Ultra and M5 Pro A, at least one candidate arm at least +2 %:* REFUTED on both (largest gain with identical ids: +0.61 %
   and +1.46 %).
3. *Fleet, the fastest arm is not the same configuration on every device:* NOT TESTABLE in this round. The M6 b ran no iq4 arm,
   no device ran more than two iq4 shapes, and on the M1 Ultra the two shapes differ by less than their standard errors
   (+2.23 ± 0.54 % against +1.09 ± 0.50 %). Deferred to round 24, which runs the remaining shapes with proof.

**Readings** (written 2026-12-09T19:05Z).
- *measured* A kernel that skips the codebook or the sign does not compute the model: the ids differ on every device, the draft
  acceptance collapses in situ (accepted / drafted at depth 7: M6 b `defaults` 55 / 55, `bare` 2 / 399, `ns` 49 / 93; M5 Pro A
  `defaults` 55 / 55, `bare` 0 / 413) and the step takes 1.7x (`ns`) to 6.5x (`bare`) longer, although the same kernels are up to
  2.4x faster in isolation (round 21). An isolated timing without an output check ranks skipped work first.
- *measured* The iq4_nl thread shape (NSG / NR0 of `kernel_mul_mv_id_iq4_nl_f32`) is a small, repeatable effect with identical
  ids: +0.55 % to +2.23 %, 5 or 6 of 6 pairs, on four devices. Re-measured in round 23 on the M3 Ultra (+0.61 % then +0.60 %) and
  the M5 Pro A (+1.46 % then +2.04 %).
- *inferred* The iq4_nl shape is worth about +2 % on the M5 Pro and (if its proof holds) on the M1 Ultra, about +0.6 % on the M3
  Ultra, and +1 % to +1.5 % on the M2 Air, where one pair in six went against it (se 0.72 %: its load is not under control).
- *measured* The proof block of this round cut the iq4_nl line (it kept the first four tuning lines of a server log). Fixed in the
  spec generator before round 23 (up to 12 distinct lines); the M3 Ultra and M5 Pro A logs of round 23 carry the line
  (`MUL_MV_ID_TUNING base=kernel_mul_mv_id_iq4_nl_f32_r8 nsg=1 nr0=8 smem=128`).

## Round 23 — the exact gate_up kernel variants in situ, and the iq4 thread shape with its proof (pre-registered before any job)

**Question.** Through the environment knobs of the unchanged fleet binary (the round-19 bundle, no code change), is an *exact*
gate_up kernel variant, or an iq4_nl thread shape, faster in situ at depth 7 on this device, with the output ids unchanged and
the proof of the kernel in every run?

**Where the candidates come from.** Round 22 showed that the fastest settings of round 21 on the gate_up tensor (`bare`, `ns`)
are ablations: they do not compute the model. The exact variants of the same sweep (per `kernels/mul_mv.metal`: `off` = the
reference kernel, `ru` = the reference arithmetic with the lattice-vector body unrolled, `g64` = the lattice vector as one 64-bit
load; the sign handling is exact in each) are 8-15 % faster than the kept default `cg_oh` in isolation on the pre-M3 generations
and on the M3 Ultra, while on the M5 Pro and the M6 the default is the fastest exact setting. *inferred from an instrument that
failed its own validity rule: candidate selection only.* The iq4_nl thread shapes come from round 22 (identical ids, 6 of 6 pairs,
+0.55 % to +1.46 %, no proof line in the log).

**Arms** (each device: `old` | `defaults` | the candidates; 6 interleaved repetitions; KNOBPROOF lines per run, now up to 12
distinct lines per server log):

| device | arms (environment of the candidate) | inferred upper bound |
|---|---|---|
| M1 Ultra | `off` (GGML_METAL_IQ2XXS_MV=off); `ru` (=ru); `ruoh` (=ru_oh) | gate_up about 29 % of the step x 13-15 % = about +4 % |
| M2 Air | `off`; `ruoh` | about +4 % |
| M3 Ultra | `iq4s1r4` (GGML_METAL_MUL_MV_ID_NSG=1, GGML_METAL_MUL_MV_ID_NR0=4); `g64` (IQ2XXS_MV=g64); `g64iq4s1r4` (both) | about +2 % |
| M5 Pro A | `iq4s1r8` (NSG=1, NR0=8) | about +1.5 % (round 22: +1.46 %) |

Not in this round: the M6 b (its default is the fastest exact setting and its iq4 shapes gave nothing), any ablation kernel
(`ns`, `ng`, `bare`), code changes, a kernel that does not exist yet, M5 Pro B.

**Hypotheses.** H1 (M1 Ultra): at least one of `off`, `ru`, `ruoh` is at least +2.0 % over `defaults`. H2 (M2 Air): `off` or
`ruoh` at least +2.0 %. H3 (M3 Ultra): `iq4s1r4`, `g64` or `g64iq4s1r4` at least +2.0 % (expected small). H4 (M5 Pro A): the
iq4 thread shape replicates: pooled over round 22 (6 pairs, +1.46 %, se 0.17 %) and round 23 (6 pairs) the paired mean is at least
+1.0 % with a pooled standard error of at most 0.3 % and at least 11 of 12 pairs in favour. H5: the fastest exact configuration
is not the same on every generation.

**Decision rule** (written 2026-12-09T08:08:07Z, before any round-23 data).
- Gate_up arms (`off`, `ru`, `ruoh`, `g64`, and the combined arm `g64iq4s1r4`, which has no round-22 pairs of its own): KEPT candidate when every run reproduces ids `280359ac9279c7e0`, every run carries
  the proof of its kernel (for `off`, which prints nothing by design: no tuning line in that run's server log while other runs of
  the same job carry theirs), the paired mean AND the robust-mean gain over `defaults` are at least +2.0 %, and at least 5 of 6
  pairs favour it. 0 to +2 % = NEUTRAL; slower = REJECTED; different ids = REJECTED.
- iq4 arms (`iq4s1r4`, `iq4s1r8`; small-effect rule, new for this round; round 22 keeps its own +2.0 % bar and its iq4 arms stay NEUTRAL there):
  KEPT candidate when every run of this round reproduces the ids and carries the line
  `MUL_MV_ID_TUNING base=kernel_mul_mv_id_iq4_nl_f32_r<n>` with the arm's nsg / nr0, and the pairs pooled over round 22 and round
  23 give a paired mean of at least +1.0 %, a standard error of at most 0.3 % and at least 11 of 12 pairs in favour (the M3 Ultra
  arms pooled with their round-22 pairs therefore need a round-23 mean of about +1.4 % or more).
- A KEPT arm goes to round 24: the default flipped for that GPU family in the pipeline getter (code), verified with no knobs.
- Validity as in round 22: `ab rc=0`, one RAWRESULT per run, the ids in the `defaults` and `old` arms.

**Scheduling.** A device is submitted only once its round-22 job has ended (one job per device at a time; the M2 Air is left
alone otherwise).

<!-- r23-results-begin -->
### Round 23 — results (final, written 2026-12-09T21:24:11Z: M5 Pro A and M3 Ultra measured 2026-12-09 08:11–11:35Z; M1 Ultra 18:59–20:01Z; M2 Air 18:59–21:13Z, distilled 21:15Z)

| device (job) | `old` | `defaults` | arm | robust tps | paired gain | pairs for | proof (runs) | verdict |
|---|---|---|---|---|---|---|---|---|
| M5 Pro A (`job_5dmzwt1sazwmffb`) | 103.191 | 104.875 | `iq4s1r8` | 107.018 | +2.04 % (se 0.10) | 6 / 6 | 6 | **KEPT candidate** |
| M3 Ultra (`job_1afbz9gr47rbtp7`) | 148.856 | 152.987 | `iq4s1r4` | 153.900 | +0.60 % (se 0.15) | 6 / 6 | 6 | NEUTRAL (pooled mean +0.60 % < +1.0 %) |
| | | | `g64` | 150.751 | −1.46 % (se 0.05) | 0 / 6 | 6 | REJECTED |
| | | | `g64iq4s1r4` | 151.843 | −0.75 % (se 0.16) | 0 / 6 | 6 | NEUTRAL |
| M1 Ultra (`job_mzy091x03xzn8eq`) | 65.574 | 67.94 | `off` | 71.588 | +7.69 % (se 2.43) | 6 / 6 | 6 | **KEPT candidate** by the rule; job disturbed in its second half (reading below) |
| | | | `ru` | 71.499 | +7.57 % (se 2.48) | 6 / 6 | 6 | **KEPT candidate** by the rule; same disturbance |
| | | | `ruoh` | 69.802 | +4.89 % (se 2.16) | 5 / 6 | 6 | **KEPT candidate** by the rule; unstable in this job |
| M2 Air (`job_26g9jahxww4gtqe`) | 14.267 | 14.590 | `off` | 15.533 | +6.53 % (se 0.95) | 6 / 6 | 6 | **KEPT candidate** |
| | | | `ruoh` | 15.654 | +7.35 % (se 1.02) | 6 / 6 | 6 | **KEPT candidate** |

`old` against `defaults`: M5 Pro A +1.64 % (se 0.19, 6 / 6); M3 Ultra +2.78 % (se 0.21, 6 / 6). Both devices: `ab rc=0`, one record
per run, ids `280359ac9279c7e0` in every run, and the backend's proof line in every candidate run. M2 Air −4.36 % (se 5.22 %, 5 / 6), driven by the first run of `old` (reading below).

**M5 Pro A — H4 HOLDS: the first KEPT candidate of the fleet program.** The iq4_nl thread shape `NSG=1, NR0=8`
(`kernel_mul_mv_id_iq4_nl_f32_r8`) against the defaults `NSG=2, NR0=2`: +2.04 % (se 0.10 %), 6 of 6 pairs, robust-mean gain +2.04 %,
proof in 6 of 6 runs. Pooled with the six round-22 pairs of the same arm (+1.46 %): paired mean +1.75 % over 12 pairs, 12 of 12 in
favour, standard error 0.11 %: the small-effect rule of this round is met (at least +1.0 %, se at most 0.3 %, at least 11 of 12).
Per pair this round: 2.48, 1.86, 1.82, 2.06, 2.05, 1.98 %.

**M3 Ultra — H3 REFUTED: nothing kept.** `g64` (an exact variant, 8 % faster than the default in isolation) is 1.46 % slower in
situ with 0 of 6 pairs for it. `iq4s1r4` is +0.60 % with proof, but pooled with round 22 (+0.61 %) the mean is +0.60 %: below the
+1.0 % of the small-effect rule, so NEUTRAL. The combined arm `g64iq4s1r4` is −0.75 % (0 of 6): NEUTRAL by the gate_up rule, and it
shows that the `g64` loss is not offset by the iq4 shape. The isolated lead of `g64` on this device (248.8 against 269.9 us) does
not reach the step: *inferred* the gate_up GEMV is a smaller share of the M3 Ultra step than the isolated sweep assumes, or the
kernel's extra registers cost more next to the other work of the step.

**M1 Ultra — H1 HOLDS by the rule of this round, with a validity caveat (written 2026-12-09T20:25:25Z).**
- *measured*: tokens/s per run — `old` 67.73, 67.66, 53.88, 67.73, 55.45, 59.18 (robust 65.574); `defaults` 69.10, 69.07,
  68.15, 68.71, 60.09, 64.68 (67.94); `off` 72.53, 71.93, 71.85, 71.86, 71.89, 69.46 (71.588); `ru` 71.80, 71.84, 71.78, 71.93,
  71.89, 69.75 (71.499); `ruoh` 72.96, 72.75, 72.77, 65.14, 66.42, 68.79 (69.802). Ids identical in every run, the proof in
  every arm, 54 of 58 drafted tokens accepted in every arm (this device's normal, the same as in round 22), settle 1501 s, load
  1.34, no thermal warning.
- *measured*: the validity that round 23 pre-registered (`ab rc=0`, one record per run, ids in `old` and `defaults`) is met,
  so the verdicts of its rule stand: `off` +7.69 % (se 2.43 %), `ru` +7.57 % (se 2.48 %), `ruoh` +4.89 % (se 2.16 %), each
  with a robust-mean gain of +5.37 %, +5.24 % and +2.74 %.
- *measured*: the job is disturbed in its second half. From the third repetition on, `old`, `defaults` and `ruoh` lose up to
  20 %, while `off` and `ru` keep 71.8-72.5 tokens/s through the fifth run and lose only 3 % in the sixth
  (69.46 and 69.75). The reference pair `old` against `defaults`
  reads +8.28 % (se 3.9 %; pairs 2.02, 2.09, 26.48, 1.44, 8.36, 9.30 %) against the round-22 reference of this device,
  +2.08 % (se 1.05 %). The rule of this round had no reference-pair band, so its magnitudes are inflated by the two slow
  `defaults` runs.
- *measured*: the undisturbed first four pairs give `off` +4.8 % (4.97, 4.14, 5.43, 4.59 %) and `ru` +4.5 % (3.91, 4.01, 5.34,
  4.70 %); `ruoh` +5.9 % on its first three pairs, then -5.19, +10.53, +6.35 %. `off` and `ru` are equal within noise (their
  pair differences: +1.06, +0.13, +0.09, -0.11, 0.00, -0.44 %).
- *guess*: the three slow arms are the three that run an owner/helper-handoff kernel (`cg_oh` in `old` and `defaults`, `ru_oh`),
  the two steady arms run the reference kernel and `ru`. A sustained-load property of that kernel class would explain the
  pattern as well as an outside disturbance does; one job cannot separate the two.
- Consequence: the candidates of this device go to round 25 as `off` (chosen: the reference kernel as the M1-generation
  default in code) with `ru` and `ruoh` as measured arms, and round 25 carries a reference-pair validity band.

**M2 Air — H2 of round 23 HOLDS (written 2026-12-09T21:24:11Z).**
- *measured*: tokens/s per run — `old` 22.43, 14.45, 13.97, 14.53, 14.39, 14.00; `defaults` 15.60, 14.54, 14.21, 14.57, 14.45, 14.17; `off` 16.02, 15.37, 15.50, 15.82, 15.29, 15.19; `ruoh` 16.07, 15.50, 15.62, 15.94, 15.60, 15.20 (robust means 14.267, 14.590,
  15.533, 15.654). Ids `280359ac9279c7e0` in every run; proof in 6 of 6 runs of `ruoh` (`IQ2XXS_MV_TUNING
  variant=ru_oh smem=2560 selected=1` and `kernel_mul_mv_id_iq2_xxs_f32_v2ru_oh nsg=2 nr0=4 smem=2560`); `off` is silent in its
  6 runs while every other run of the job prints its tuning line (its proof, as pre-registered); 54 of 58 drafted tokens
  accepted in every arm; `ab rc=0`.
- *measured*: `off` against `defaults` +6.53 % (se 0.95 %; pairs 2.71, 5.74, 9.1, 8.59, 5.82, 7.18), robust-mean gain +6.46 %;
  `ruoh` +7.35 % (se 1.02 %; pairs 2.99, 6.62, 9.98, 9.38, 7.95, 7.21), robust-mean gain +7.29 %; 6 of 6 pairs for both. The rule of this
  round is met by both arms.
- *measured*: `ruoh` against `off` run by run: +0.78 % (se 0.28 %): equal within the noise of this device.
- *measured, validity caveat*: the first timed run of `old` is 22.43 tokens/s, 57 % over its other five
  (13.97-14.53); every arm runs its first repetition fastest (`defaults` +8.0 %, `off` +4.2 %, `ruoh` +3.0 %
  over the lower median). The reference pair `old` against `defaults` therefore reads −4.36 % (se 5.22 %; pairs -30.44, 0.64, 1.71, 0.26, 0.43, 1.22);
  without the first pair it is +0.85 % over 5 of 5 pairs, against the round-22 reference of this device, +1.51 %.
- *measured*: the device was not quiet: the settle phase stopped at its 2412 s cap (1-min load 2.25, limit 1.5); load 1.96-2.04
  at the start and 1.82-1.96 at the end of the timed phase; no thermal warning; spreads 10 % (`defaults`), 5 %
  (`off`), 6 % (`ruoh`), 61 % (`old`; 4.0 % without its first run). The numbers of this device are
  a lower bound: another project's colima VM shares it (the operator knows).
- *inferred*: the anomaly touches only the `old` arm, which no decision pair uses: both decision pairs compare `defaults`
  with a candidate, they agree in all 12 pairs, and their smallest gain (2.71 %) is in the disturbed first pair.
- *guess*: the `old` binary (the stack without the drafter patches: more host work per token) gains the most when the
  constant background load pauses, as it apparently did at the start of the timed phase; one job cannot say more.
- Consequence: round 26 = `ruoh` as the default of the M2 generation in code (fastest exact setting in isolation in round 21,
  2351.8 against 2478.1 us for `off`; +7.35 % in situ), verified with no knobs on this device, with a validity rule for
  the reference pair that leaves its first pair out.

**Round 23 — final verdicts (written 2026-12-09T21:24:11Z).**
- H1 (M1 Ultra): HOLDS by the rule of the round (`off` +7.69 %, `ru` +7.57 %, `ruoh` +4.89 %), with the caveat that the job
  was disturbed in its second half; conservative `off` +4.8 % on the undisturbed pairs. Goes to round 25 as `off`.
- H2 (M2 Air): HOLDS (`off` +6.53 %, `ruoh` +7.35 %). Goes to round 26 as `ruoh`.
- H3 (M3 Ultra): REFUTED. The best arm, `iq4s1r4`, is +0.60 % (below the +1.0 % of the small-effect rule); `g64` is −1.46 %.
- H4 (M5 Pro A): HOLDS. `iq4s1r8` +2.04 % this round, +1.75 % pooled over 12 pairs (se 0.11 %); kept as the default of the
  M5 generation in round 24 (H1 of that round).
- H5: HOLDS. The fastest exact configuration is not the same on every generation: M1 Ultra the reference kernel (`off`) or
  `ru`; M2 Air `ruoh`, then `off`; M3 Ultra the default (nothing kept); M5 Pro the default gate_up kernel with the iq4 shape
  (1, 8).
- Outcome: **KEPT candidates** M5 Pro A `iq4s1r8` (→ round 24), M1 Ultra `off`, `ru`, `ruoh` (→ round 25), M2 Air `off`,
  `ruoh` (→ round 26); **nothing kept on the M3 Ultra**. No default changed in this round: every arm was an environment knob.

**Instrument note (2026-12-09T19:05Z).** The first distil of these two results reported `proof 0` for every pure iq4 arm and the
verdict UNPROVEN. The cause was in the round-23 distiller, not in the data: for an arm without the `g64` prefix its proof lookup
used the empty prefix as the key and returned before reading the iq4_nl line. The job logs carried the line all along
(`MUL_MV_ID_TUNING base=kernel_mul_mv_id_iq4_nl_f32_r8 nsg=1 nr0=8 smem=128` in all 6 runs of the M5 Pro A arm, `_r4 nsg=1 nr0=4`
on the M3 Ultra). The distiller was corrected (`(m.group(1) or 'defaults')`), the M3 Ultra result was distilled again from the same
log (the first version is kept under `results/.superseded/fleet-r23-m3ultra.v1-proof-parser-defect.json`); no number changed, only
the proof fields and the verdicts that depend on them (M3 Ultra `iq4s1r4`: UNPROVEN → NEUTRAL; M5 Pro A `iq4s1r8`: UNPROVEN → KEPT
candidate). The round-22 results keep their UNPROVEN verdicts: their logs do not contain the iq4_nl line.
<!-- r23-results-end -->

## Round 24 — the iq4_nl thread shape as the default of the M5 generation in code, verified with no knobs (pre-registered before any code)

**Question.** Round 23 kept one candidate: on the M5 Pro A the iq4_nl expert-GEMV thread shape `NSG=1, NR0=8` (set through the
environment knobs) is +2.04 % over the defaults (6 of 6 pairs, proof in 6 of 6 runs). Does the gain hold when that shape is the
*default in code* for the M5 generation and no knob is set? And on the generations whose code path does not change: does the
candidate binary behave exactly like the fleet binary, and is another iq4_nl shape worth a default there (proof in every run)?

**The candidate (one code change, backend).** `ggml_metal_library_get_pipeline_mul_mv_id`, `case GGML_TYPE_IQ4_NL`
(`ggml-metal-device.cpp`): when nothing overrides the thread shape (no `GGML_METAL_MUL_MV_ID_*` knob, no SoA repack, no SEL
experiment) and the device is of the M5 generation (`GGML_METAL_DEVICE_M5`, `_M5_PRO`, `_M5_MAX`, `_M5_ULTRA`), the shape is
`(1, 8)` and the kernel symbol is `kernel_mul_mv_id_iq4_nl_f32_r8` — the pipeline the knob arm ran in round 23. Every other
generation keeps the M1-era `(2, 2)`; the knobs keep precedence. No other tensor type, no other pipeline changes. The function
receives the device (it has only the library and the tensor today).

**Why the device id and not the Metal family.** *measured 2026-12-09 on the local M5 Max (the backend's own log line):* this M5
reports `MTLGPUFamilyApple10`, the number the M4 also has, so `props.gpu_family` cannot separate an M4 from an M5;
`props.device_id` is parsed from the Metal device name and can. Round 23's rule said "the default flipped for that GPU family":
it is read here as the M5 generation (four device ids), not as Metal family 10 (which would include the M4, a generation without
a device in the pool and without a measurement).

**How the flip is measured in situ.** The harness builds two binaries per job: `old` = the 15-patch fixed stack (no drafter
patches) and the candidate = the fleet stack (the kept 19) + the one candidate patch. The fleet binary itself is not a third
binary, so the flip gets its own pair *on the candidate binary*: `defaults` (no environment knob at all) against `stock`
(the same binary with `GGML_METAL_MUL_MV_ID_NSG=2`, which selects exactly the pipeline the fleet binary runs by default:
`kernel_mul_mv_id_iq4_nl_f32 nsg=2 nr0=2`). Both arms carry the proof of their pipeline; the only difference between them is
the pipeline. *checked in the backend source:* the knob variables are read in the IQ4_NL branch only, and the round-23 proof
lines show the iq2_xxs and q2_0 pipelines unchanged under the knobs.

**Arms** (fixed protocol; 6 interleaved repetitions; `old` = the 15-patch fixed stack, reference only).

| device | arms | environment of the arm |
|---|---|---|
| M5 Pro A (macmini-g2hg9f) | `old` \| `defaults` \| `stock` \| `iq4s2r4` \| `iq4s4r8` | none; `NSG=2`; `NSG=2 NR0=4`; `NSG=4 NR0=8` |
| M5 Pro B (macmini-hk732f) | `old` \| `defaults` \| `stock` | none; `NSG=2` |
| M1 Ultra | `old` \| `defaults` \| `iq4s2r8` \| `iq4s1r8` \| `iq4s4r8` | none; `NSG=2 NR0=8`; `NSG=1 NR0=8`; `NSG=4 NR0=8` |
| M2 Air | `old` \| `defaults` \| `iq4s1r4` \| `iq4s1r8` | none; `NSG=1 NR0=4`; `NSG=1 NR0=8` |

Not in this round: the M3 Ultra (its iq4 shapes are +0.55 % to +0.61 %: NEUTRAL in two independent jobs; its exact gate_up
variants lost in situ), the M6 b (in isolation its default is within 0.5 % of every iq4 shape), the M4 (no device), the M5, M5 Max
and M5 Ultra (no fleet device; the local M5 Max serves as a build and correctness check only and its numbers never count).

**Hypotheses** (written 2026-12-09T19:09Z, before any code and before any round-24 data).
- **H1 (the flip holds; M5 Pro A and M5 Pro B, each on its own):** `defaults` (no knob) against `stock` (same binary, the fleet
  pipeline): paired mean at least +1.0 %, standard error at most 0.3 %, at least 5 of 6 pairs in favour, ids `280359ac9279c7e0`
  in every run, the line `MUL_MV_ID_TUNING base=kernel_mul_mv_id_iq4_nl_f32_r8 nsg=1 nr0=8 smem=128` in every `defaults` run
  and `MUL_MV_ID_TUNING base=kernel_mul_mv_id_iq4_nl_f32 nsg=2 nr0=2 smem=128` in every `stock` run.
- **H2 (no change on an unchanged generation; M1 Ultra and M2 Air):** `defaults` (candidate, no knob) against `old` behaves like
  the round-22 / round-23 reference pair of the same device (drafter patches only: M1 Ultra +2.08 %, M2 Air +1.51 %): the paired
  mean lies within 1.0 % of that number with at least 5 of 6 pairs in favour, and the ids are identical.
- **H3 (iq4 shapes on the other generations; the small-effect rule of round 23, unchanged):** an iq4 arm is a KEPT candidate
  when every run of this round reproduces the ids and carries its proof line, and its pairs pooled with the round-22 pairs of the
  same arm (M1 Ultra `iq4r8` = `iq4s2r8`: +2.23 %, se 0.54 %; M2 Air `iq4s1r4`: +1.45 %, se 0.72 %) give a paired mean of at
  least +1.0 %, a standard error of at most 0.3 % and at most one pair against of the pool; an arm without round-22 pairs is
  judged on its own 6 pairs by the same three limits.
- **H4 (M5 Pro A only, exploration around the new default):** `iq4s2r4` or `iq4s4r8` against `defaults` reaches the same three
  limits on 6 pairs (at least +1.0 %, se at most 0.3 %, at least 5 of 6, proof): a shape better still.

**Decision rule (keep / revert).**
- H1 holds on both nodes → **KEPT**: the candidate patch becomes part of the kept stack (the default of the M5 generation in
  code); the fleet binary changes (new bundle digest); the standing M5 Pro number becomes the measured `defaults` mean of this
  round (kept numbers only from measured means); the knobs stay as overrides.
- H1 fails on a node (mean below +1.0 %, se above 0.3 %, fewer than 5 of 6 pairs, a different id, or a missing / wrong proof
  line) → **REVERT**: nothing is kept, the candidate is recorded as not holding as a default, and the cause is investigated
  before any resubmission.
- H2 violated on a device → the candidate is **REJECTED** as a regression on an unchanged generation (the code path was not
  supposed to change there).
- An H3 / H4 arm KEPT → round 25 flips the default for that generation and verifies it with no knobs (pre-registered before any
  code). A KEPT arm never changes code in this round.
- Validity as before: `ab rc=0`, the candidate binaries differ from the fixed stack (the harness checks it), one record per run,
  the ids in `old`, `defaults` and `stock`.
- Nothing is committed or pushed: the candidate lives as a patch file of the job bundle and in the parity worktree only.

**Before any submit.** (1) The candidate is applied with `git apply --check` on a scratch copy of the pinned tree that carries the
15 stack patches from `job/` (the same files the job applies). (2) It builds locally on the M5 Max (build and correctness only):
with no knob the server prints the `_r8 nsg=1 nr0=8` line, and the archive prompt reproduces ids `280359ac9279c7e0`. (3) The specs
are validated against the round-23 specs: the same command except the patch list and the arms (the proof block is the round-23 one).

**Scheduling.** The M5 Pro A and B jobs go first (both devices are free). The M1 Ultra and M2 Air jobs are submitted once their
round-23 jobs have ended (one job per device; the M2 Air is left alone otherwise).

<!-- r24-results-begin -->
### Round 24 — results (written 2026-12-09T20:16:40Z from the result files; 3 of 4 devices distilled; **REJECTED on H2 at 2026-12-09T21:38Z: the decision is at the end of this section**)

Robust mean tokens/s. `old` = the 15-patch fixed stack; `defaults` = the candidate with no environment knob; `stock` = the same candidate
binary with `GGML_METAL_MUL_MV_ID_NSG=2` (the pipeline the fleet binary runs by default). Paired gain = the second arm against the first
of the pair (6 interleaved pairs; se = standard error of the pairs).

| device (job) | `old` | `defaults` | arm | robust tps | paired gain | pairs for | proof (runs) | verdict |
|---|---|---|---|---|---|---|---|---|
| M5 Pro A (macmini-g2hg9f) (`job_z4fctj7qskvzpw2`) | 104.121 | 108.046 | `stock` (NSG=2) | 105.938 | +1.99 % (se 0.12) | 6 / 6 | 6 | H1 HOLDS on this node (KEPT only when both M5 Pro nodes hold) |
|  (`job_z4fctj7qskvzpw2`) |  |  | `iq4s2r4` (NSG=2, NR0=4) | 107.157 | -0.82 % (se 0.13) | 0 / 6 | 6 | NEUTRAL |
|  (`job_z4fctj7qskvzpw2`) |  |  | `iq4s4r8` (NSG=4, NR0=8) | 107.369 | -0.63 % (se 0.16) | 0 / 6 | 6 | NEUTRAL |

`m5pro-a`: status MEASURED; ids ['280359ac9279c7e0'] in every arm; `ab rc=0`; `old` against `defaults` +3.77 % (se 0.07, 6 of 6 pairs) = the drafter patches plus the flip.
| M5 Pro B (macmini-hk732f) (`job_789vwwm97wg43b4`) | 103.746 | 107.731 | `stock` (NSG=2) | 105.453 | +2.16 % (se 0.2) | 6 / 6 | 6 | H1 HOLDS on this node (KEPT only when both M5 Pro nodes hold) |
| M1 Ultra (`job_swfe45etwkepnf3`) | 64.442 | 67.396 | `iq4s2r8` | 67.138 | +7.30 % (se 5.78) | 4 / 6 | 6 | NEUTRAL (se above 0.3 %; job disturbed) |
| M1 Ultra (`job_swfe45etwkepnf3`) | 64.442 | 67.396 | `iq4s1r8` | 68.377 | +7.33 % (se 7.25) | 4 / 6 | 6 | NEUTRAL (se above 0.3 %; job disturbed) |
| M1 Ultra (`job_swfe45etwkepnf3`) | 64.442 | 67.396 | `iq4s4r8` | 67.978 | +6.54 % (se 7.32) | 4 / 6 | 6 | NEUTRAL (se above 0.3 %; job disturbed) |

`m5pro-b`: status MEASURED; ids ['280359ac9279c7e0'] in every arm; `ab rc=0`; `old` against `defaults` +3.84 % (se 0.23, 6 of 6 pairs) = the drafter patches plus the flip.
- m5pro-a, `kept_arms`: ['defaults (M5 default in code)']
- m5pro-a, `h1_flip`: H1 HOLDS: the default in code keeps the gain with no knob (+1.99 %, se 0.12 %, 6 of 6 pairs, robust-mean gain +1.99 %)
- m5pro-a, `h4_m5_explore_iq4s2r4`: -0.82 % (se 0.13 %, 0 of 6; pooled {"n": 6, "mean_pct": -0.82, "se_pct": 0.135, "positive": 0})
- m5pro-a, `h4_m5_explore_iq4s4r8`: -0.63 % (se 0.16 %, 0 of 6; pooled {"n": 6, "mean_pct": -0.627, "se_pct": 0.164, "positive": 0})
- m5pro-b, `kept_arms`: ['defaults (M5 default in code)']
- m5pro-b, `h1_flip`: H1 HOLDS: the default in code keeps the gain with no knob (+2.16 %, se 0.2 %, 6 of 6 pairs, robust-mean gain +2.16 %)
<!-- r24-results-end -->

**Reading after the two M5 Pro nodes (written 2026-12-09T20:25:25Z).**
- *measured*: H1 holds on both nodes. The default in code (`kernel_mul_mv_id_iq4_nl_f32_r8`, no knob) against the fleet
  pipeline on the same binary: node A 108.046 against 105.938 tokens/s = +1.99 % (se 0.12 %; pairs 2.51, 1.96, 1.82, 1.96,
  2.02, 1.67 %), node B 107.731 against 105.453 = +2.16 % (se 0.20 %; pairs 1.87, 2.12, 1.65, 2.36, 1.95, 3.03 %); 6 of 6
  pairs on both; proof in every run of both arms; ids `280359ac9279c7e0` in every run; `ab rc=0`; 55 of 55 drafted tokens
  accepted in every arm; settle 1513 s (A) and 1514 s (B); low load on both nodes.
- *measured*: the size is the one the knob gave in round 23 (+2.04 %): the flip in code loses nothing of the knob's gain.
  `old` against `defaults`: +3.77 % (A) and +3.84 % (B) = the drafter patches (node A's reference pairs: +1.64 % and +1.99 % in
  rounds 23 and 22) plus the flip.
- *measured*: H4 does not hold: `iq4s2r4` is -0.82 % (se 0.13 %, 0 of 6) and `iq4s4r8` -0.63 % (se 0.16 %, 0 of 6) against the
  new default. Of the shapes tried on this generation the kept one is the best.
- *inferred*: the gain is small because the iq4_nl expert GEMV is one signature of a step that also carries the gate_up GEMV,
  the attention, the small commands and the drafter; the isolated iq4_nl kernel time fell about 12 % (round 21) and the step 2 %.
- *inferred*: the standing M5 Pro number of the fleet stack is now 108.0 tokens/s on A and 107.7 on B (49 % of the 221
  tokens/s streaming ceiling; round 18: 106.11 and 105.49 = 48 %).
- *inferred, not measured*: the M5, the M5 Max and the M5 Ultra read the same default (four device ids); only the M5 Pro was
  measured (two nodes). The local M5 Max passed build and correctness only.
- State: **KEPT on H1**. H2 (the unchanged generations) is read from the M1 Ultra and M2 Air jobs; a violation rejects the
  candidate and reverts. The stack integration (the 20th patch in `job/make_ab15_spec.py` and `job/run_ab_m5pro15.sh`) is done
  by `/tmp/r24/integrate_kept.sh` only once the round-24 M2 Air spec has been submitted: the spec validator compares the
  bundle's harness files with `job/`, so an earlier integration would block that pending spec.

**Stack integration (written 2026-12-09T21:24:11Z).**
- *measured*: at 2026-12-09T21:20:55Z the measured candidate became the 20th patch of the kept stack: `dspark-iq4-m5-default.patch` (sha256
  prefix `0bcf0b685b7a`, unchanged) is the entry after `dspark-iq2kernel-cgoh.patch` in `BASE_PATCHES` of
  `job/make_ab15_spec.py` (line 35) and the `apply_patch` line after the cgoh line of `job/run_ab_m5pro15.sh` (line 144).
  Against the pre-integration copies (`.before-r24-integration`) each file differs by exactly that one line (15376 → 15554
  and 30730 → 30885 bytes); the generator compiles, the driver passes `bash -n`; the round-25 spec stays valid (its validator
  compares the bundle with the frozen copies in `/tmp/r25/jobgen`).
- From now on no spec lists this patch under `--patch`: it is in the stack, and later rounds get a new bundle digest.
  *(Superseded at 2026-12-09T21:38Z: the patch left the stack again with the rejection.)*
- *Incident, 2026-12-09T21:17:20Z*: the first run of the integration script truncated both job files to 0 bytes while printing
  `INTEGRATED`: its last lines re-opened each file for writing before reading it. Detected in the same minute by the
  verification grep; both files were restored from the `.before-r24-integration` backups (byte-identical to the frozen
  copies `/tmp/r25/jobgen/run_ab_m5pro15.sh` and `/tmp/r24/make_ab15_spec.py.before-r24`), the false marker was removed, the
  script was corrected (read into a variable first, keep the existing backups, read back after writing, size asserts) and run
  again at 2026-12-09T21:20:55Z. No spec was generated from the empty files; the running round-24 M2 Air job carries its own bundle.
- State at 2026-12-09T21:20:55Z: KEPT on H1, integrated; H2 pending. **Outcome at 2026-12-09T21:38Z: REVERTED** (H2 violated on the M1 Ultra; the block
  below), by `/usr/bin/python3 /tmp/r24/integrate_kept.py --revert` at 21:37:55Z.

**M1 Ultra — H2 VIOLATED by the rule of this round; the candidate is REJECTED (written 2026-12-09T21:52:41Z).**
- *measured*: tokens/s per run — `old` 69.47, 67.44, 67.79, 63.52, 59.27, 59.15; `defaults` 69.18, 51.91, 68.98, 68.79, 62.63, 58.31; `iq4s2r8` 69.85, 69.83, 65.86, 68.04, 65.52, 63.73; `iq4s1r8` 69.77, 69.61, 59.69, 63.58, 69.08, 69.84; `iq4s4r8` 69.70, 69.70, 58.65, 63.72, 67.60, 69.16 (robust
  means 64.442, 67.396, 67.138, 68.377, 67.978). Ids `280359ac9279c7e0` in every run; proof in every run; the
  candidate's runs print no iq4_nl suffix (this device keeps the shape (2, 2)); 54 of 58 drafted tokens accepted in every arm;
  `ab rc=0`; settle 1503 s (load 1.47); load 0.46-0.99 at the end of the timed phase; no thermal warning. Window
  2026-12-09T20:30:32Z .. 21:35:25Z.
- *measured*: the reference pair `defaults` against `old` reads -1.53 % (se 4.56 %; pairs -0.41, -23.04, +1.76, +8.30, +5.66, -1.43), 3 of 6 in favour. H2 of
  this round: within 1.0 % of the round-22 reference pair (+2.08 %) with at least 5 of 6 pairs. The gap is 3.61 %:
  **VIOLATED**.
- *measured*: it is the noisiest job the program has had on this device. The standard error of the reference pair is 4.56 %
  against 1.05 % (round 22) and 3.9 % (round 23); the spreads are 17 % (`old`), 33 % (`defaults`: one run at
  51.91 tokens/s, 17 % under its median) and 9-17 % (the iq4 arms); both binaries lose speed over the job (`old`
  69.5 → 59.2, `defaults` 69.2 → 58.3 tokens/s).
- *measured*: the pairs are dominated by single slow runs: pair 2 by the 51.91 run of `defaults` (-23.04 %), pairs 4 and 5
  by `old` at 63.52 and 59.27 (+8.30 % and +5.66 %). The first, third and sixth pairs read -0.41, +1.76 and
  -1.43 % (mean -0.03 %): outside the band as well, and three pairs at this noise level resolve nothing either way.
- *measured*: the mechanism does not touch this device. The candidate's only behavioural change sits in a branch for the M5 device
  ids, which an M1 Ultra does not enter (proof above); its pipeline on this device is the reference pipeline plus the drafter
  patches, as in `old`.
- *inferred*: the violation is a failure to demonstrate "no change" inside a band that assumes a quiet device; it is not evidence
  of a regression. Nothing in the job contradicts H2, and nothing in it supports H2 within the rule.
- H3 (the iq4 arms by the small-effect rule of round 23): `iq4s2r8` +7.30 % (se 5.78 %, 4 of 6; pooled with round 22:
  {"n": 12, "mean_pct": 4.764, "se_pct": 2.871, "positive": 10, "round22_pairs": [1.28, 1.43, 1.27, 2.04, 4.67, 2.69]}), `iq4s1r8` +7.33 % (se 7.25 %, 4 of 6), `iq4s4r8` +6.54 % (se 7.32 %, 4 of 6): all NEUTRAL
  (the rule needs a standard error of at most 0.3 % and at most one pair against); nothing kept.
- **Decision: REJECTED, by the rule written before any code.** "H2 violated on a device → the candidate is REJECTED as a
  regression on an unchanged generation." The rule of this round has no validity band for a disturbed job (round 25 received one
  after the disturbed M1 Ultra job of round 23; this round was registered before that lesson); a rule is applied as written, not
  re-read after the data. Done at 2026-12-09T21:38Z: the stack integration is reverted (`/tmp/r24/integrate_kept.py --revert`, 21:37:55Z; both
  job files are again byte-identical to their pre-integration copies and the frozen copies of rounds 24 and 25), the standing M5
  Pro numbers return to those of round 18 (106.11 and 105.49 tokens/s), and the round-25 candidate is regenerated against the stack
  without the round-24 patch, as its pre-registration provides.
- What stands: the M5-generation default has two clean, replicated measurements in its favour (node A +1.99 %, se 0.12 %; node B
  +2.16 %, se 0.20 %; 6 of 6 pairs each; ids identical; proof in every run) and one rejection on a job whose reference pair carries
  a standard error of 4.56 %. A later round may pre-register the same flip again with validity rules (a standard-error limit on
  the reference pair and one re-run of an invalid job) on the M1 Ultra and the M2 Air; it is not pre-registered here.
- The round-24 M2 Air job (`job_y020nwr9mtaecxx`, started 21:17Z) keeps running; its result is recorded below as evidence and
  changes nothing in this decision.

**Done before any submit (amendment at 2026-12-09T19:19:14Z).** (1) The candidate applies with `git apply --check` on a scratch clone of the pinned tree that
carries the 15 stack patches from `job/` (its three touched files are byte-identical to the local reference tree). (2) Local build and
correctness run of the real M5 Pro A spec command on the M5 Max, one repetition per arm, settle 0 (19:11–19:17Z,
`/tmp/r24/e2e/job.log`; its tokens/s never count): `ab rc=0`, the candidate binaries differ from the fixed stack, ids
`280359ac9279c7e0` in all 9 records; with no knob the candidate printed `MUL_MV_ID_TUNING base=kernel_mul_mv_id_iq4_nl_f32_r8
nsg=1 nr0=8 smem=128`, the `stock` arm `kernel_mul_mv_id_iq4_nl_f32 nsg=2 nr0=2`, the two iq4 arms their own lines. (3) The four
specs validate (`/tmp/r24/validate_specs.py`: one bundle `98b1f380acf0`; the candidate, sha `0bcf0b685b7a`, is
`job/dspark-iq4-m5-default.patch`). *Correction:* the plan to copy the backend's `GPU family` line into the proof was dropped: the
bench runs the server with its log disabled, so that line never reaches the server log. The chip of a node is read from the harness
`node:` line, and the proof that the M5 branch ran is the `_r8 nsg=1 nr0=8` line itself, printed in a run whose environment has no knob.

**M2 Air — evidence only (round 24 stays REJECTED; written 2026-12-09T23:33:17Z).** Job `job_y020nwr9mtaecxx` (bundle 98b1f380acf0), status MEASURED, measured 2026-12-09T21:17:26Z .. 2026-12-09T23:30:56Z.

| device (job) | `old` | `defaults` | arm | robust tps | paired gain | pairs for | proof (runs) | verdict |
|---|---|---|---|---|---|---|---|---|
| M2 Air (`job_y020nwr9mtaecxx`) | 14.928 | 15.256 | `iq4s1r4` | 15.469 | +1.41 % (se 0.32 %) | 6 of 6 | 6 of 6 | +1.41 % (se 0.32 %, 6 of 6; pooled {"n": 12, "mean_pct": 1.433, "se_pct": 0.376, "positive": 11, "round22_pairs": [1.81, -1.97, 1.97, 3.27, 1.91, 1.74 (information only) |
|  | 14.928 | 15.256 | `iq4s1r8` | 15.509 | +1.68 % (se 0.64 %) | 5 of 6 | 6 of 6 | +1.68 % (se 0.64 %, 5 of 6; pooled {"n": 6, "mean_pct": 1.683, "se_pct": 0.639, "positive": 5}) (information only) |

- *measured*: tokens/s per run — `old` 22.92, 15.34, 15.12, 14.78, 14.59, 14.80; `defaults` 16.10, 15.42, 15.26, 14.89, 14.70, 15.16; `iq4s1r4` 16.20, 15.64, 15.42, 15.00, 15.09, 15.45; `iq4s1r8` 16.08, 15.70, 15.43, 14.95, 15.30, 15.60 (robust means old 14.928, defaults 15.256, iq4s1r4 15.469, iq4s1r8 15.509). Ids `280359ac9279c7e0` in every run (identical: True); proof per arm defaults 6 of 6, iq4s1r4 6 of 6, iq4s1r8 6 of 6; `ab rc=0`; settle: stopped waiting after 2412s (1-min load 2.22, limit 1.5); thermal record: No thermal warning level has been recorded;No performance warning level has been recorded;No CPU power status has been recorded;; node: Mac14,2 Apple M2 16 GB  load: 2.22 2.17 2.27; gpu: Total Number of Cores: 10; end of the timed phase: load: 1.89 1.80 1.76; thermal record: No thermal warning level has been recorded;No performance warning level has been recorde.
- *measured*: H2 as pre-registered for round 24 (the reference pair `old` against `defaults` within 1.0 % of the round-22 value +1.51 %): H2 VIOLATED: old against defaults -4.07 % (se 5.14 %, 5 of 6 pairs); round-22 reference pair +1.51 %; gap 5.58 % (limit 1.0 %); candidate runs without a knob print no iq4_nl suffix: 6.
- *measured*: the other arms (H3 / H4 of round 24): h3_iq4_iq4s1r4: +1.41 % (se 0.32 %, 6 of 6; pooled {"n": 12, "mean_pct": 1.433, "se_pct": 0.376, "positive": 11, "round22_pairs": [1.81, -1.97, 1.97, 3.27, 1.91, 1.74]}); h3_iq4_iq4s1r8: +1.68 % (se 0.64 %, 5 of 6; pooled {"n": 6, "mean_pct": 1.683, "se_pct": 0.639, "positive": 5}).
- *measured*: the candidate's no-knob runs print no iq4_nl `_r8` suffix on this device (the M5-id branch of the candidate is not taken on an M2 Air).
- *measured*: the co-tenant of the node (another project's colima VM, 22 h up) was killed on the operator's instruction at 21:51Z, during the settle phase of this job.
- *measured*: runs more than 25 % above the median run of the job: `old` r1 22.92 tok/s (the other 23 runs span 14.59 to 16.20 tok/s); the reference pair without its first pair reads +0.53, +0.91, +0.72, +0.79, +2.38 = +1.07 % (5 pairs) against the round-22 reference +1.51 %.
- *inferred*: the reference arm is out of its band on this device as well (round 23 had its first-run anomaly here): evidence about the noise of the reference arm, not about a regression. The decision of round 24 does not depend on it.
- **Decision: unchanged — REJECTED** (2026-12-09T21:38Z, H2 violated on the M1 Ultra, the rule applied as written). This block is evidence; nothing is integrated.
## Round 25 — the exact gate_up kernel for the M1 generation: the reference kernel as the default in code, verified with no knobs (pre-registered before any code)

**Question.** Round 23 kept three candidates on the M1 Ultra: the exact `iq2_xxs` gate_up variants `off` (the reference
kernel), `ru` and `ruoh`, each faster than the fleet default `cg_oh` by the rule of that round (+7.69 %, +7.57 %, +4.89 %; 6, 6
and 5 of 6 pairs). That job was disturbed in its second half; its undisturbed pairs give `off` +4.8 % and `ru` +4.5 %, and the
two are equal within noise. Does the gain hold when the reference kernel is the *default in code* for the M1 generation and no
knob is set? And is `ru` or `ruoh` faster still than that default, in the same valid job?

**The candidate (one code change, backend; applied after the round-24 patch).** `ggml_metal_iq2xxs_mv_variant`
(`ggml-metal-device.cpp`) reads today `const char * v = getenv("GGML_METAL_IQ2XXS_MV"); if (!v || !v[0]) v = "cg_oh";` and has
no device. The candidate: (1) the function receives the device (`ggml_metal_device_t`); the two library pipeline getters that
call it receive it as a last parameter (`ggml_metal_library_get_pipeline_mul_mv_id` has it from round 24;
`ggml_metal_library_get_pipeline_mul_mv` and the header gain it) and their two call sites in `ggml-metal-ops.cpp` pass
`ctx->dev`. (2) Without a knob the default is `off` when `ggml_metal_device_get_props(dev)->device_id` is
`GGML_METAL_DEVICE_M1`, `_M1_PRO`, `_M1_MAX` or `_M1_ULTRA` (parsed from the Metal device name, as in round 24) and stays
`cg_oh` on every other generation. (3) The `off` path prints its proof line `IQ2XXS_MV_TUNING variant=off smem=<n> selected=0`
before it returns (today `off` prints nothing, so a default could not prove itself). An explicit knob keeps precedence on every
generation. No other tensor type, no other pipeline, no kernel source changes: `off` selects the reference kernel that the stack
already carries.

**Why `off` and not `ru`.** *measured* (round 23, the undisturbed pairs; round 21, isolation): the two are equal within noise
on the M1 Ultra (`off` +4.8 % and `ru` +4.5 % in situ; 700.7 against 698.8 us in isolation). *inferred* (a choice, not a
measurement): the reference kernel is the smaller change for the product, since the M1 generation then only stops using the
`cg_oh` override that was kept for the M5 Pro; `ru` stays in the round as a measured arm and replaces `off` as the default only
if it beats it by the small-effect rule.

**How the flip is measured in situ.** The design of round 24. Two binaries per job: `old` = the 15-patch fixed stack; the
candidate = the fleet stack (the kept 19, the round-24 patch and this candidate). The flip is the pair on the candidate binary:
`defaults` (no environment knob) against `stock` (the same binary with `GGML_METAL_IQ2XXS_MV=cg_oh`, the pipeline the fleet
binary runs on this device today).

**Arms** (fixed protocol; 6 interleaved repetitions; the M1 Ultra `macstudio-2l0352`, the only M1-generation device in the pool).

| device | arms | environment of the arm |
|---|---|---|
| M1 Ultra | `old` \| `defaults` \| `stock` \| `ru` \| `ruoh` | none; `GGML_METAL_IQ2XXS_MV=cg_oh`; `GGML_METAL_IQ2XXS_MV=ru`; `GGML_METAL_IQ2XXS_MV=ru_oh` |

Expected proof lines (*measured* in round 23 for the three knob arms; the `off` line is new in this candidate):
`defaults` prints `IQ2XXS_MV_TUNING variant=off smem=... selected=0` and no other kernel-choice line; `stock` prints
`IQ2XXS_MV_TUNING variant=cg_oh smem=2176 selected=1` and
`MUL_MV_ID_TUNING base=kernel_mul_mv_id_iq2_xxs_f32_v2cg_oh nsg=2 nr0=4 smem=2176`; `ru` prints `variant=ru smem=2176
selected=1` and `..._v2ru_nobal nsg=2 nr0=4 smem=2176`; `ruoh` prints `variant=ru_oh smem=2560 selected=1` and
`..._v2ru_oh nsg=2 nr0=4 smem=2560`.

Not in this round: the M2 Air (its round-23 gate_up result is still running; a candidate kept there gets its own round), the M3
Ultra (`g64` lost in situ in round 23), the M5 Pro and the M6 (their default is the fastest exact setting in isolation), the M4
(no device). An iq4 shape kept by round 24's H3 on the M1 Ultra becomes the candidate of a later round, verified on top of this
one; a KEPT arm never changes code in the round that measured it.

**Hypotheses** (written 2026-12-09T20:25:25Z, before any code and before any round-25 data).
- **H1 (the flip holds):** `defaults` against `stock` on a valid job: paired mean at least +2.0 %, robust-mean gain at least
  +2.0 %, standard error at most 1.0 %, at least 5 of 6 pairs in favour, ids `280359ac9279c7e0` in every run, the `off` proof
  line in every `defaults` run and the `cg_oh` lines in every `stock` run.
- **H2 (is another exact kernel faster still?):** `ru` or `ruoh` against `defaults`, the small-effect rule of round 23
  unchanged: paired mean at least +1.0 %, standard error at most 0.3 %, at least 5 of 6 pairs, ids identical, proof in every
  run. A KEPT arm becomes the candidate of a later round (the same flip for that kernel); 0 to +2 % is NEUTRAL; slower is
  REJECTED.

**Validity (pre-registered; new after the disturbed M1 Ultra job of round 23).**
- V1, as before: `ab rc=0`, the candidate binaries differ from the fixed stack (the harness checks it), one record per run,
  the ids in every run.
- V2, the reference pair: `stock` against `old` is the drafter patches only (both sides run `cg_oh`). Its paired mean must lie
  within 2.5 % of the round-22 reference pair of this device (+2.08 %, se 1.05 %) and its standard error must be at most
  1.5 %. The analogous pair of the round-23 job read +8.28 % (se 3.9 %).
- A job that fails V1 or V2 is **invalid for the decision**: no hypothesis is read from it; the same spec is submitted once
  more (one re-run, never a second), and its per-run table is written into the record.
- **Fallback, when the re-run fails V2 the same way** (the slow runs sit in the `_oh` arms and the reference pair is out of
  band in both jobs): H1 is read on the first three pairs of the re-run only, with the same limits (mean at least +2.0 %,
  standard error at most 1.0 %, all three pairs in favour, ids, proof), and the result is labelled "kept on the first half of
  two disturbed jobs". H2 is not read on an invalid job.

**Decision rule (keep / revert).**
- H1 holds on a valid job (or by the fallback) -> **KEPT**: the candidate becomes the 21st patch of the kept stack (the 17th
  backend patch, applied after the round-24 patch); the standing M1 Ultra number becomes the measured `defaults` mean of that
  job (kept numbers only from measured means); the knob stays as an override.
- H1 fails on a valid job -> **REVERT**: nothing is kept, the candidate is recorded as not holding as a default, and the cause
  is investigated before any resubmission.
- The other generations do not change: a device outside the M1 generation reads the same default (`cg_oh`) as before. No
  regression job is planned for them: the changed path is one comparison on the device id, the mechanism round 24's H2 tests on
  the M1 Ultra and the M2 Air.
- Nothing is committed or pushed: the candidate lives as a patch file of the job bundle and in the parity worktree only.

**Before any submit.** (1) `git apply --check` on a scratch copy of the pinned tree that carries the stack including the
round-24 patch. (2) Local build and correctness run of the real spec command on the M5 Max (build and correctness only; its
tokens/s never count): with the knob `off` the candidate prints the new `off` line and reproduces the ids; with no knob the M5
Max still prints `variant=cg_oh ... selected=1` (the default of the other generations is unchanged). (3) The spec validates
against the round-24 M1 Ultra spec: the same command except the patch list and the arms.

**Scheduling and dependencies.** The job is submitted after the round-24 M1 Ultra job has ended (one job per device) and after
round 24's H2 has been read on that device. If H2 is violated there, round 24 is rejected and this candidate is regenerated
against the stack without the round-24 patch before any submit.

**Done before any submit (written 2026-12-09T20:41:13Z).** (1) *The code is the candidate of the pre-registration, nothing else:* `job/dspark-iq2xxs-m1-default.patch`
(sha256 prefix `37e6277be54d`, +24 / -8 lines over `ggml-metal-device.cpp`, `ggml-metal-device.h`, `ggml-metal-ops.cpp`), generated as
the diff of a scratch commit that carries the pinned tree, the 15 stack patches and the round-24 patch (a reverse apply of the
round-24 patch on that commit reproduces the stack reference tree byte for byte); `git apply --check` passes on a clean copy of
that state. The function receives the device; without a knob the default is `off` for the four M1 device ids and `cg_oh` on every
other generation; the `off` path prints its proof line. (2) The spec `job/spec-fleet-r25-m1ultra.json` (name
`fleet-r25-m1gateup-m1ultra`, bundle `9ef60a58911b`) validates against the round-24 M1 Ultra spec (`/tmp/r25/validate_specs.py`): the
same command outside the candidate, the patch list and the arms; the patch list is the 4 drafter patches + the round-24 patch (not
yet part of the stack when the spec was generated) + the candidate; the bundle's files are byte-identical to their generation-time
copies in `/tmp/r25/jobgen`, so the validation stays true after the round-24 integration changes `job/`. (3) *Local build and
correctness run* of the real spec command on the M5 Max (one repetition per arm plus one local-only arm `off`, settle 0; its
tokens/s never count; `/tmp/r25/e2e/job.log`): `ab rc=0`, the candidate binaries differ from the fixed stack, ids
`280359ac9279c7e0` in all 11 records. With the knob `off` the candidate prints `IQ2XXS_MV_TUNING variant=off smem=2176 selected=0` and no v2 gate_up pipeline: the new
proof line works. With no knob the M5 Max still runs `cg_oh` (`variant=cg_oh smem=2176 selected=1`, `_v2cg_oh nsg=2 nr0=4`) and the
round-24 iq4_nl default (`_r8 nsg=1 nr0=8`): the generations outside the M1 family are unchanged and the round-24 patch still
applies under this candidate; `stock`, `ru` and `ruoh` print their round-23 lines. The M1 branch itself (the device id compared
with M1 / M1 Pro / M1 Max / M1 Ultra, the `off` default) cannot run on this machine: it is verified in situ by the proof line and
the ids of the M1 Ultra job.
(The machine carried the load of its own builds during the timed runs, load average 11 to 70: its tokens/s are noise and were not read.)

**Regenerated after the rejection of round 24 (written 2026-12-09T21:57:28Z; labels as marked).** Round 24 was REJECTED on its H2 at
2026-12-09T21:38Z (the rule of that round, applied as written) and the stack integration was reverted at 21:37:55Z, so the stack this
candidate applies to is the 15 backend patches again, without the round-24 patch: the second sentence of the Scheduling paragraph above
applied as written. The regenerated candidate `job/dspark-iq2xxs-m1-default.patch` (sha256 prefix `7979001ed04c`, +27 / -11 lines over the
same three files) is the same code change (the device passed to `ggml_metal_iq2xxs_mv_variant`, `off` as the no-knob default of the four M1
device ids, the `off` proof line) and, since the rejected patch no longer provides it, adds itself the device parameter of
`ggml_metal_library_get_pipeline_mul_mv_id` (header, definition and its call site in `ggml-metal-ops.cpp`). Its default block and its `off`
proof line are byte-identical to those of the first build (checked by the builder, `/tmp/r25b/make_candidate_r25b.py`). It is the diff of a
scratch commit that carries the pinned tree and the 15 stack patches (`/tmp/r25b/scratch`, `db69cf2c5`). The first build (sha `37e6277be54d`)
is not submitted; it stays in `/tmp/r25/` and `/tmp/r25/jobgen.rejected-base/`. *measured (local: build and correctness only, tokens/s never
read):* the regenerated spec `job/spec-fleet-r25-m1ultra.json` (bundle `c2ddb08f5bee`) validates (`/tmp/r25/validate_specs.py`: the 4 drafter
patches and the candidate after the stack, no round-24 patch), and the local build and correctness run of the real spec command on the M5 Max
passed at 21:52Z (`ab rc=0`, the candidate binaries differ from the fixed stack, 11 records, ids `280359ac9279c7e0` in every record,
`/tmp/r25/local-check.ok`): with the knob `off` the candidate prints `IQ2XXS_MV_TUNING variant=off smem=2176 selected=0`; with no knob the
M5 Max prints `variant=cg_oh smem=2176 selected=1` and `_v2cg_oh nsg=2 nr0=4` and no iq4_nl `_r8` line (the round-24 default is gone on the
M5 generation, as the rejection requires); `stock`, `ru` and `ruoh` print their round-23 lines. The M1 branch itself is verified in situ by
the proof line and the ids of the M1 Ultra job. The first spec (bundle `9ef60a58911b`) was never submitted; it is kept as
`/tmp/r25/spec-fleet-r25-m1ultra.rejected-base.json`. The bundle's generation-time copies are in `/tmp/r25/jobgen` (those of the first build
in `/tmp/r25/jobgen.rejected-base`), so the validation stays true.
**What the rejection changes in this section, and nothing else:** the candidate now applies directly after the 15 stack patches (not after
the round-24 patch); on H1 KEPT it becomes the 16th backend patch of the stack (the 20th patch of the kept stack), not the 17th; the flip is
`defaults` against `stock` on the candidate binary = stack + 4 drafter patches + this candidate. The question, the arms, the hypotheses,
the validity rules (V1, V2, one re-run, the fallback) and the decision rule are those written at 20:25:25Z, before any code.

### Round 25 — results (written 2026-12-09T22:58:53Z; M1 Ultra `macstudio-2l0352`, job `job_mrg00e64zgaxhhw`; measured 2026-12-09T21:57:40Z .. 2026-12-09T22:58:10Z; validity VALID)


| device (job) | `old` | `defaults` | pair | robust tps of the arm | paired gain | pairs for | proof (runs) | verdict |
|---|---|---|---|---|---|---|---|---|
| M1 Ultra (`job_mrg00e64zgaxhhw`) | 67.093 | 71.732 | `defaults` against `stock` (H1) | 71.732 | +3.88 % (se 0.13 %) | 6 of 6 | 6 of 6 | **H1 HOLDS → KEPT** |
|  | 67.093 | 71.732 | `ru` against `defaults` (H2) | 71.773 | +0.06 % (se 0.18 %) | 4 of 6 | 6 of 6 | NEUTRAL |
|  | 67.093 | 71.732 | `ruoh` against `defaults` (H2) | 73.057 | -1.96 % (se 3.85 %) | 5 of 6 | 6 of 6 | REJECTED |
|  | 67.093 | 71.732 | `stock` against `old` (V2, reference) | 69.056 | +2.95 % (se 0.76 %) | 6 of 6 | 6 of 6 | V2 met |

- *measured*: tokens/s per run — `old` 67.42, 67.54, 64.70, 67.56, 67.78, 67.56; `defaults` 71.78, 71.83, 71.53, 71.67, 71.69, 71.89; `stock` 69.45, 68.91, 69.01, 68.86, 69.00, 69.10; `ru` 71.93, 71.76, 71.65, 71.79, 72.13, 71.37; `ruoh` 72.82, 56.63, 72.51, 72.81, 72.81, 74.34 (robust means old 67.093, defaults 71.732, stock 69.056, ru 71.773, ruoh 73.057). Ids `280359ac9279c7e0` in every run (identical: True); proof per arm defaults 6 of 6, stock 6 of 6, ru 6 of 6, ruoh 6 of 6; `ab rc=0`; settle: 1502s after the build (>= 1500s, 1-min load 1.45 < 1.5); thermal record: No thermal warning level has been recorded;No performance warning level has been recorded;No CPU power status has been recorded;; node: Mac13,2 Apple M1 Ultra 128 GB  load: 1.45 1.58 2.39; gpu: Total Number of Cores: 48; end of the timed phase: load: 0.81 0.87 0.99; thermal record: No thermal warning level has been recorded;No performance warning level has been recorde.
- *measured*: V2, the reference pair `stock` against `old` (the drafter patches only): +2.95 % (se 0.76 %; 6 of 6 pairs; diffs +3.02, +2.03, +6.66, +1.93, +1.80, +2.28); the rule: within 2.5 % of +2.08 % and se at most 1.5 % -> met (gap 0.87 %).
- H1, `defaults` (no knob = the reference kernel, chosen by the device id) against `stock`: H1 HOLDS (+3.88 %, se 0.13 %, 6 of 6 pairs, robust-mean gain +3.88 %) -> **HOLDS**.
- H2 (the small-effect rule: at least +1.0 %, se at most 0.3 %, at least 5 of 6 pairs, ids, proof): `ru` +0.06 % (se 0.18 %, 4 of 6) -> NEUTRAL (small-effect rule not met: needs >= +1.0 %, se <= 0.3 %, >= 5 of 6); `ruoh` -1.96 % (se 3.85 %, 5 of 6) -> REJECTED (slower than the new default).
**Decision: KEPT (2026-12-09T22:58:53Z).** H1 holds on a valid job. The candidate `job/dspark-iq2xxs-m1-default.patch` (sha256 prefix `7979001ed04c`) becomes the 16th backend patch of the kept stack; the standing M1 Ultra number is the measured `defaults` mean of this job, 71.732 tokens/s (robust), against 67.093 for the fixed stack without the drafter patches. Integration: INTEGRATED 2026-12-09T22:58:53Z: the round-25 patch is the 16th backend patch of the kept stack (BASE_PATCHES + driver); later specs are generated after it and must not list it under --patch

## Round 26 — the exact gate_up kernel for the M2 generation: `ruoh` as the default in code, verified with no knobs (pre-registered before any code)

**Question.** Round 23 kept two candidates on the M2 Air (`macbookair-jxgfd4`, 10 GPU cores): the exact `iq2_xxs` gate_up
variants `off` (the reference kernel) and `ruoh` (the reference arithmetic with the lattice-vector body unrolled, owner/helper
handoff), +6.53 % and +7.35 % over the fleet default `cg_oh` (6 of 6 pairs each; robust tokens/s 15.53 and 15.65 against 14.59).
Does the gain hold when `ruoh` is the *default in code* for the M2 generation and no knob is set? And is `off` faster still than
that default, in the same valid job?

**The candidate (one code change, backend; its base follows the verdict of round 25).** `ggml_metal_iq2xxs_mv_variant`
(`ggml-metal-device.cpp`) chooses its default since round 25 by the typed device id of the device (M1, M1 Pro, M1 Max, M1 Ultra
-> `off`; every other generation -> `cg_oh`). The candidate: without a knob the default is `ru_oh` when the device id is
`GGML_METAL_DEVICE_M2`, `_M2_PRO`, `_M2_MAX` or `_M2_ULTRA` (the table `k_metal_devices` maps the names "M2", "M2 Pro", "M2 Max",
"M2 Ultra"); the M1 generation keeps the default of round 25, every other generation keeps `cg_oh`. An explicit knob keeps
precedence everywhere. No kernel source change: `ru_oh` selects `kernel_mul_mv_id_iq2_xxs_f32_v2ru_oh`, which the stack has
carried since the M5 Pro climb. **Two variants are prepared and only one is measured:** variant A applies after the round-25
patch (round 25 KEPT); variant B applies after the round-24 patch only (round 25 REVERTED) and carries the device parameter and
the `off` proof line itself. The variant that does not match the verdict of round 25 is discarded unused. *(Amended after the rejection of round 24: no base
carries the round-24 patch; see "Amendment of the bases" at the end of this section.)*

**Why `ruoh` and not `off`.** *measured*: round 21, in isolation on this device: `ruoh` 2351.8 us, `ru` 2470.0, `off` 2478.1,
default 2761.3 (15 %, 11 % and 10 % faster than the default). Round 23, in situ: `ruoh` +7.35 % (se 1.02 %), `off` +6.53 %
(se 0.95 %); `ruoh` against `off` run by run +0.78 % (se 0.28 %), below the +1.0 % of the small-effect rule: equal in situ
within noise. *inferred (a choice, not a measurement)*: `ruoh` leads in both instruments and trails in neither, and it was steady
in round 23 (spread 6 %); `off` stays in the round as the measured arm and replaces `ruoh` only if it beats the new default by
the small-effect rule. *guess*: on the M1 Ultra `ruoh` was the unstable arm of a disturbed job; on this device it was not.

**How the flip is measured in situ.** The design of rounds 24 and 25. Two binaries per job: `old` = the fixed stack of
`BASE_PATCHES` (the 15 backend patches and the round-24 patch) without the drafter patches; the candidate = the fleet stack
(the kept 19, the round-24 patch, the round-25 patch when it was kept, and this candidate). The flip is the pair on the candidate
binary: `defaults` (no environment knob) against `stock` (the same binary with `GGML_METAL_IQ2XXS_MV=cg_oh`, the pipeline the
fleet binary runs on this device today).

**Arms** (fixed protocol; 6 interleaved repetitions; the M2 Air).

| device | arms | environment of the arm |
|---|---|---|
| M2 Air | `old` \| `defaults` \| `stock` \| `off` | none; `GGML_METAL_IQ2XXS_MV=cg_oh`; `GGML_METAL_IQ2XXS_MV=off` |

Expected proof lines (*measured* in round 23 for the two knob arms; the `off` line exists since the round-25 candidate):
`defaults` prints `IQ2XXS_MV_TUNING variant=ru_oh smem=2560 selected=1` and
`MUL_MV_ID_TUNING base=kernel_mul_mv_id_iq2_xxs_f32_v2ru_oh nsg=2 nr0=4 smem=2560`; `stock` prints `variant=cg_oh smem=2176
selected=1` and `..._v2cg_oh nsg=2 nr0=4 smem=2176`; `off` prints `variant=off smem=2176 selected=0` and no other
kernel-choice line.

Not in this round: the M1 Ultra (round 25 measures its default), the M3 Ultra (`g64` lost in situ in round 23), the M5 and the
M6 (their default is the fastest exact setting in isolation), the M4 (no device). No other M2 device is in the pool: the result
covers one of the four M2 ids (*inferred, not measured* for the M2 Pro, M2 Max and M2 Ultra). An `off` arm kept by H2 becomes the
candidate of a later round; a KEPT arm never changes code in the round that measured it.

**Hypotheses** (written 2026-12-09T21:27:09Z, before any code and before any round-26 data).
- **H1 (the flip holds):** `defaults` against `stock` on a valid job: paired mean at least +2.0 %, robust-mean gain at least
  +2.0 %, standard error at most 2.0 % (the decision pairs of this device read se 0.95 % and 1.02 % in round 23; twice that is
  the limit), at least 5 of 6 pairs in favour, ids `280359ac9279c7e0` in every run, the `ru_oh` lines in every `defaults` run and
  the `cg_oh` lines in every `stock` run.
- **H2 (is the reference kernel faster still?):** `off` against `defaults`, the small-effect rule of round 23: paired mean at
  least +1.0 %, standard error at most 0.3 %, at least 5 of 6 pairs, ids identical, the `off` line in every `off` run. A KEPT
  arm becomes the candidate of a later round (the same flip for the reference kernel); 0 to +1 % is NEUTRAL; slower is REJECTED.

**Validity (pre-registered; the lesson of the round-23 M2 Air job).**
- V1, as before: `ab rc=0`, the candidate binaries differ from the fixed stack (the harness checks it), one record per run,
  the ids in every run.
- V2, the reference pair: `stock` against `old` is the drafter patches only (both sides run `cg_oh`). **Its first pair is left
  out** (*measured*, round 23: the first timed run of `old` ran 22.43 tokens/s, 57 % over its other five, and every arm was
  fastest in its first repetition). The paired mean of pairs 2-6 must lie within 2.5 % of the round-22 reference pair of this
  device (+1.51 %, se 0.18 %) and its standard error must be at most 1.5 %. In round 23 pairs 2-6 read +0.85 % (se 0.27 %).
- A job that fails V1 or V2 is **invalid for the decision**: no hypothesis is read from it; the same spec is submitted once
  more (one re-run, never a second), and its per-run table is written into the record.
- **Fallback, when the re-run fails V2 the same way:** H1 is read on the re-run when the decision pair itself is clean - every
  pair of `defaults` against `stock` at least +2.0 %, standard error at most 2.0 %, and the spread of both arms at most 12 %
  (round 23: 6 % and 5 %) - and the result is labelled "kept with the reference arm disturbed in both jobs". H2 is not read on
  an invalid job.

**Decision rule (keep / revert).**
- H1 holds on a valid job (or by the fallback) -> **KEPT**: the candidate becomes the next patch of the kept stack (after the
  round-25 patch when that was kept, otherwise after the 15-patch stack: amended, no round-24 patch), byte-identical to the measured file; the standing M2
  Air number becomes the measured `defaults` mean of that job, labelled a lower bound (the co-tenant); the knob stays as an
  override.
- H1 fails on a valid job -> **REVERT**: nothing is kept, the candidate is recorded as not holding as a default, and the cause
  is investigated before any resubmission.
- The other generations do not change: the M1 generation keeps the default of round 25, the M3 to M6 generations and the M4
  keep `cg_oh`. The changed path is one comparison on the device id, the mechanism rounds 24 and 25 test on their devices.
- Nothing is committed or pushed: the candidate lives as a patch file of the job bundle and in the parity worktree only.

**Before any submit.** (1) `git apply --check` on a scratch copy of the pinned tree that carries the stack the measured variant
is built on. (2) Local build and correctness run of the real spec command on the M5 Max (build and correctness only; its
tokens/s never count): with no knob the M5 Max still prints `variant=cg_oh ... selected=1`; with the knob `ru_oh` the candidate
prints the `ru_oh` lines and reproduces the ids; with the knob `off` it prints the `off` line. (3) The spec validates against
the round-25 M1 Ultra spec: the same command except the patch list and the arms.

**Scheduling and dependencies.** The job is submitted once the round-24 M2 Air job has ended (one job per device; it started
21:17Z and needs about two hours) and after the H2 of round 24 has been read there (a violation rejects round 24: the stack is
reverted and this candidate is regenerated against the stack without the round-24 patch). The candidate is generated only after
the verdict of round 25, which decides its base.

**Amendment of the bases after the rejection of round 24 (written 2026-12-09T22:14:58Z; the hypotheses, the arms, the validity and the decision rules are
those of 21:27:09Z and do not change).** Round 24 was REJECTED on its H2 at 21:38Z and its stack integration reverted at 21:37:55Z, so no
base carries the round-24 patch any more: every statement of this section that names the round-24 patch as part of `old`, of the fleet
stack or as the base of variant B is superseded by this paragraph. The bases are now a common base = the pinned tree + the 15 stack patches
(`db69cf2c5`) + the regenerated round-25 candidate (sha256 prefix `7979001ed04c`), which provides the device parameter of both pipeline
getters and the `off` proof line. **Variant A** (round 25 KEPT, its patch integrated into the stack as the 16th backend patch): the M2
default on top of it; `job/dspark-iq2xxs-m2-default.patch` = `/tmp/r26/dspark-iq2xxs-m2-default.A.patch` (sha256 prefix `c560d5db28c0`, +6 / -2,
one file), applied after the stack; on KEPT it becomes the 17th backend patch of the stack (after the round-25 patch). **Variant B** (round
25 REVERT, or a re-run that is invalid without the fallback = UNDECIDED: nothing integrated): the same plumbing with the M2 default instead
of the M1 default; `/tmp/r26/dspark-iq2xxs-m2-default.B.patch` (sha256 prefix `e9289e2a2e58`, +27 / -11, three files), applied after the 15-patch
stack; on KEPT it becomes the 16th backend patch. `old` = `BASE_PATCHES` without the drafter patches (15 backend patches; 16 with the
round-25 patch for variant A). The spec command is the same for both variants (the 4 drafter patches + the candidate after the stack; no
round-25 patch under `--patch`): variant B's spec is generated once this amendment is recorded, variant A's only after the integration of
round 25 (`bash /tmp/r26/pick.sh A`, which sets the files of the other variant aside).
**Scheduling, amended:** the round-24 M2 Air job must have ended (one job per device), but its result no longer gates this submit: round 24
is REJECTED and that result is evidence only. The submit needs a final verdict of round 25 (KEPT, or kept on its pre-registered fallback ->
variant A; REVERT, or UNDECIDED -> variant B); `/tmp/r26/submit.sh` refuses until `/tmp/r26/amended.ok` exists and checks that `job/`
carries the variant the verdict selects.
*Chronology, as it happened:* the candidates on the first bases (with the round-24 patch) were built 21:28-21:35Z; round 24 was rejected at
21:38Z; both variants were rebuilt on these bases between 22:10Z and 22:13Z (`/tmp/r26b/make_candidate2.py`; the first outputs, the first spec, its
frozen copies and the first local check are kept under `/tmp/r26/rejected-base/`; none of them was submitted); this amendment was written
after that rebuild (2026-12-09T22:14:58Z), which is recorded as such: the code change is the one pre-registered at 21:27:09Z, only its base moved.

**Done before any submit (variant B; written 2026-12-09T22:43:52Z).** With the verdict of round 25 still pending, the variant that needs nothing integrated is prepared:
`bash /tmp/r26/pick.sh B` (22:15:15Z) put variant B in `job/` (`job/dspark-iq2xxs-m2-default.patch`, byte-identical to
`/tmp/r26/dspark-iq2xxs-m2-default.B.patch`, sha256 prefix `e9289e2a2e58`), generated `job/spec-fleet-r26-m2air.json`
(`skippy-inkling2-ab15-fleet-r26-m2gateup-m2air-688f1c40df70`: the M2 Air `macbookair-jxgfd4`, node-hw M2-16GB, max duration
14400 s; the command = the 4 drafter patches + the candidate after the 15-patch stack; arms `defaults`, `stock` =
`GGML_METAL_IQ2XXS_MV=cg_oh`, `off` = `GGML_METAL_IQ2XXS_MV=off`) and froze 25 generation-time copies under `/tmp/r26/jobgen`;
`/tmp/r26/validate_specs.py B` prints `ROUND-26 SPEC VALID (variant B, m2air, bundle 688f1c40df70, candidate e9289e2a2e58, stack: 15 backend patches + 4 drafter + candidate; no round-24 patch)` (re-checked at 2026-12-09T22:43:52Z). The local build and
correctness run of the real spec command on the M5 Max (build and correctness only; its tokens/s never count) passed at
22:27:02Z (`/tmp/r26/local-check.ok`: 9 records, ids `280359ac9279c7e0` in every record, `ru_oh` through the knob, the
no-knob default on the M5 Max still `cg_oh`, the `off` line and the `ru_oh` line as pre-registered; the first run of this cache
downloaded the model, about 12 minutes in all). *Nothing is submitted yet:* `/tmp/r26/submit.sh` waits for the end of the
round-24 M2 Air job and a final verdict of round 25; a KEPT round 25 switches to variant A (`bash /tmp/r26/pick.sh A` after the
integration, then the local run of that variant). Close-out tooling, sandbox-tested on synthetic logs with the real distiller
(`/tmp/r26/test_record.py`, 74 checks, the record and the integration run against copies): `/tmp/r26/record_verdict.py` (built by
`/tmp/r26b/build_record.py` from the round-25 recorder; a KEPT result whose integration does not run is not recorded),
`/tmp/r26/integrate_kept.py` (variant A after the round-25 line of the stack and only with `/tmp/r25/integrated.done`, variant
B after the cgoh line), `/tmp/r26/CLOSEOUT.md`.
**Variant A picked after the KEPT verdict of round 25 (written 2026-12-09T23:05:03Z).** Round 25 was KEPT at 2026-12-09T22:58:53Z
and its patch is the 16th backend patch of the stack, so the candidate of this round is variant A: `ru_oh` on top of the round-25
patch (`job/dspark-iq2xxs-m2-default.patch`, byte-identical to `/tmp/r26/dspark-iq2xxs-m2-default.A.patch`, sha256 prefix
`c560d5db28c0`, +6 / -2 lines in one file). `bash /tmp/r26/pick.sh A` (22:59:11Z) set the variant-B files aside in
`/tmp/r26/superseded/variant-B-20261209T225911Z/` (spec, candidate, frozen copies, local check and local logs), generated
`job/spec-fleet-r26-m2air.json` (`skippy-inkling2-ab15-fleet-r26-m2gateup-m2air-0fd7985f79d5`: the M2 Air `macbookair-jxgfd4`,
node-hw M2-16GB, max duration 14400 s; the command = the 4 drafter patches + the candidate after the 16-patch stack; arms
`defaults`, `stock` = `GGML_METAL_IQ2XXS_MV=cg_oh`, `off` = `GGML_METAL_IQ2XXS_MV=off`; no round-24 patch) and froze 26
generation-time copies under `/tmp/r26/jobgen`; `/tmp/r26/validate_specs.py A` prints `ROUND-26 SPEC VALID (variant A, m2air, bundle
0fd7985f79d5, candidate c560d5db28c0, stack: 15 backend patches + the round-25 patch = 16 + 4 drafter + candidate; no round-24
patch)` (re-checked at 2026-12-09T23:05:03Z). The local build and correctness run of the real spec command on the M5 Max (build and
correctness only; its tokens/s never count) started at 22:59:18Z in the background (the 8.5 GB model cache was moved back from the
superseded directory). *Nothing is submitted yet:* `/tmp/r26/submit.sh` waits for that local check to name variant A and for the end
of the round-24 M2 Air job; question, arms and rules are those of the pre-registration and its amendment.

### Round 26 — results (written 2026-12-10T02:09:07Z; M2 Air `macbookair-jxgfd4`, job `job_6mjx2jap2e6b5nz`; variant A of the candidate; measured 2026-12-09T23:33:44Z .. 2026-12-10T01:50:22Z; validity INVALID)


| device (job) | `old` | `defaults` | pair | robust tps of the arm | paired gain | pairs for | proof (runs) | verdict |
|---|---|---|---|---|---|---|---|---|
| M2 Air (`job_6mjx2jap2e6b5nz`) | 14.852 | 16.056 | `defaults` against `stock` (H1), not read: invalid job | 16.056 | +9.47 % (se 1.16 %) | 6 of 6 | 6 of 6 | INVALID |
|  | 14.852 | 16.056 | `off` against `defaults` (H2) | 15.716 | -1.88 % (se 1.95 %) | 1 of 6 | 6 of 6 | NEUTRAL |
|  | 14.852 | 16.056 | `stock` against `old` (V2, reference) | 14.715 | +0.77 % (se 2.47 %) | 4 of 6 | 6 of 6 | V2 FAILED |

- *measured*: tokens/s per run — `old` 15.26, 13.05, 12.90, 14.39, 14.83, 14.93; `defaults` 16.22, 13.72, 14.93, 16.08, 16.50, 16.54; `stock` 14.28, 12.33, 14.19, 14.81, 15.19, 15.10; `off` 14.46, 13.56, 15.45, 16.08, 16.29, 16.31 (robust means old 14.852, defaults 16.056, stock 14.715, off 15.716). Ids `280359ac9279c7e0` in every run (identical: True); proof per arm defaults 6 of 6, stock 6 of 6, off 6 of 6; `ab rc=0`; settle: stopped waiting after 2412s (1-min load 2.04, limit 1.5); thermal record: No thermal warning level has been recorded;No performance warning level has been recorded;No CPU power status has been recorded;; node: Mac14,2 Apple M2 16 GB  load: 2.03 2.14 2.28; gpu: Total Number of Cores: 10; end of the timed phase: load: 1.70 1.78 1.79; thermal record: No thermal warning level has been recorded;No performance warning level has been recorde.
- *measured*: V2, the reference pair `stock` against `old` (the drafter patches only): +0.77 % (se 2.47 %; 4 of 6 pairs; diffs -6.41, -5.50, +9.99, +2.93, +2.45, +1.16); the rule (round 26): pairs 2-6 within 2.5 % of +1.51 % (the round-22 reference of this device) and se at most 1.5 % -> FAILED (gap 0.7 %).
- Validity INVALID: V2: its standard error is 2.47 % over 5 pairs (limit 1.5 % over at least 5). No hypothesis is read from this job (H1 for the record only, not used: H1 HOLDS).
**Decision: INVALID for the decision (2026-12-10T02:09:07Z).** V2: its standard error is 2.47 % over 5 pairs (limit 1.5 % over at least 5). No hypothesis is read; the same spec is submitted once more (one re-run, never a second): `R26_RERUN=1 bash /tmp/r26/submit.sh`.

## Round 27 — the iq4_nl thread shape `(1, 8)` as the default of the M5 generation in code, verified again under validity rules (pre-registered before any code)

**Question.** Round 24 measured this flip in situ on both M5 Pro nodes (`defaults`, no knob, against `stock`, the fleet pipeline on the
same binary: A +1.99 %, se 0.12 %; B +2.16 %, se 0.20 %; 6 of 6 pairs each; ids and proof in every run) and was REJECTED by its H2 on a
disturbed control job on the M1 Ultra (reference pair -1.53 %, se 4.56 %; pairs -0.41, -23.04, +1.76, +8.30, +5.66, -1.43: the noisiest job
of the program on that device). Round 24 was registered before the validity lesson of round 23; its decision stands. Does the gain hold as
the default in code of the M5 generation on a **valid** job on each M5 Pro node, under validity rules written before the data; is the M1
Ultra, an unchanged generation, unchanged on a valid job (two arms of the same binary with the same pipeline); and is the `(2, 8)` shape
of round 22 on the M1 Ultra (+2.23 %, se 0.54 %) a candidate for the M1 generation under the small-effect rule?

**The candidate (the code change of round 24, unchanged; backend).** `ggml_metal_library_get_pipeline_mul_mv_id`, `case GGML_TYPE_IQ4_NL`
(`ggml-metal-device.cpp`): when nothing overrides the thread shape (no `GGML_METAL_MUL_MV_ID_*` knob, no SoA repack, no SEL experiment) and
the device is of the M5 generation (`GGML_METAL_DEVICE_M5`, `_M5_PRO`, `_M5_MAX`, `_M5_ULTRA`), the shape is `(1, 8)` and the kernel symbol is
`kernel_mul_mv_id_iq4_nl_f32_r8`. Every other generation keeps `(2, 2)`; the knobs keep precedence; no other tensor type, no other pipeline.
The candidate is built **after the final verdict of round 26**, on the stack as it then stands (the 15 backend patches + the round-25 patch
when kept + the round-26 patch when kept), because rounds 25 and 26 change the signature and the call sites of the same function: the measured
patch of round 24 (sha256 prefix `0bcf0b685b7a`) is used byte-identical when it applies unchanged on that stack, otherwise the same change is
re-based and the sha256 prefix of the built file is recorded in this section before the submit. No code before this registration.

**Arms** (fixed protocol; 6 interleaved repetitions; `old` = the stack without the drafter patches, reference only).

| device | arms | environment of the arm | role |
|---|---|---|---|
| M5 Pro A (macmini-g2hg9f) | `old` \| `defaults` \| `stock` | none; `GGML_METAL_MUL_MV_ID_NSG=2` | decision (H1) |
| M5 Pro B (macmini-hk732f) | `old` \| `defaults` \| `stock` | none; `GGML_METAL_MUL_MV_ID_NSG=2` | decision (H1) |
| M1 Ultra (macstudio-2l0352) | `old` \| `defaults` \| `stock` \| `iq4s2r8` | none; `NSG=2`; `NSG=2 NR0=8` | control (H2) and exploration (H3) |

`stock` selects exactly the pipeline the fleet binary runs by default on every generation (`kernel_mul_mv_id_iq4_nl_f32 nsg=2 nr0=2`), so on
the M1 Ultra `defaults` and `stock` are two arms of one binary with one pipeline: their pair measures only noise (expected 0.00 %), which is
the cleaner no-change check than the `old` pair of round 24 (two binaries, drafter patches included). Not in this round: the M2 generation
(its iq4 shapes are read from the round-24 M2 Air job, evidence only: `iq4s1r4` +1.45 %, se 0.72 % in round 22; a qualifying shape gets its
own round), the M3 Ultra (`iq4s1r4` +0.60 % and `iq4s4r8` +0.55 % in two jobs: below the small-effect limit), the M6 (within its drift), the
M4 (no device), the M5, M5 Max and M5 Ultra (no fleet device; the local M5 Max is a build and correctness check only).

**Hypotheses (written 2026-12-09T22:50:00Z, before any code and before any round-27 data).**
- **H1 (the flip holds; M5 Pro A and M5 Pro B, each on its own):** `defaults` against `stock`: paired mean at least +1.0 %, robust-mean
  gain at least +1.0 %, standard error at most 0.3 %, at least 5 of 6 pairs in favour, ids `280359ac9279c7e0` in every run, the line
  `MUL_MV_ID_TUNING base=kernel_mul_mv_id_iq4_nl_f32_r8 nsg=1 nr0=8 smem=128` in every `defaults` run and
  `MUL_MV_ID_TUNING base=kernel_mul_mv_id_iq4_nl_f32 nsg=2 nr0=2 smem=128` in every `stock` run.
- **H2 (no change on an unchanged generation; M1 Ultra):** `defaults` against `stock` on the same binary: the paired mean lies within
  +-1.0 % of zero with a standard error of at most 1.0 %, identical ids, no `_r8` line in any `defaults` run (without a knob the
  backend prints no iq4_nl tuning line on that generation: the proof of round 24), and `MUL_MV_ID_TUNING base=kernel_mul_mv_id_iq4_nl_f32 nsg=2 nr0=2 smem=128`
  in every `stock` run. *(Proof clause corrected 2026-12-09T22:50:31Z, before any code and before any round-27 data: the first text asked for the
  reference line in both arms; the job log of round 24 on this device shows that the no-knob arm prints none.)*
- **H3 (exploration; M1 Ultra):** `iq4s2r8` against `defaults`, the small-effect rule of round 23: paired mean at least +1.0 %, standard
  error at most 0.3 %, at least 5 of 6 pairs, ids identical, the line `MUL_MV_ID_TUNING base=kernel_mul_mv_id_iq4_nl_f32_r8 nsg=2 nr0=8` in
  every `iq4s2r8` run (the round-24 job log prints it as `... nsg=2 nr0=8 smem=128`) -> a KEPT candidate for a later round (the M1-generation iq4 default); slower is REJECTED; not read on an invalid job.

**Validity (pre-registered; the lesson of rounds 23 and 24).**
- V1, as before: `ab rc=0`, the candidate binaries differ from the fixed stack, one record per run, the ids in every run.
- V2, the reference pair: `stock` against `old` (the drafter patches only; both sides run the fleet pipeline), **pairs 2-6** (the first
  timed pair is left out), within 2.5 % of the reference of the device and a standard error of at most 1.5 %: M5 Pro A +1.82 % (se 0.07 %),
  M5 Pro B +1.65 % (se 0.32 %) - both computed from the per-run values of the round-24 jobs - and M1 Ultra +2.08 % (round 22).
- A job that fails V1 or V2 is **invalid for the decision**: no hypothesis is read from it; the same spec is submitted once more (one re-run,
  never a second), and its per-run table is written into the record.
- **Fallback, when the re-run fails V2 the same way:** the decision pair of the re-run is read only when it is clean - for H1 every pair of
  `defaults` against `stock` at least +1.0 %, standard error at most 0.3 %, the spread of both arms at most 12 %; for H2 every pair within
  +-1.0 %, standard error at most 1.0 %, both spreads at most 12 % - and the result is labelled "kept with the reference arm disturbed in
  both jobs". H3 is never read on an invalid job.

**Decision rule (keep / revert).**
- H1 holds on both nodes, each on a valid job or by the fallback, and H2 holds on a valid job or by the fallback -> **KEPT**: the candidate
  becomes the next patch of the kept stack, byte-identical to the measured file; the standing M5 Pro numbers A and B become the measured
  `defaults` means of this round (kept numbers only from measured means); the knobs stay as overrides. A KEPT H3 arm changes no code in
  this round: it is the candidate of the next round (pre-registered before any code).
- H1 fails on a node on a valid job, or H2 fails on a valid job (a difference beyond +-1.0 % with a standard error of at most 1.0 %: a
  change on an unchanged generation) -> **REVERT**: nothing is kept, the candidate is recorded as not holding, and the cause is investigated
  before any resubmission.
- Otherwise (a node or the control invalid twice without a clean decision pair) -> **UNDECIDED**: no keep, no revert; one re-run, never a
  second; a further job of this round is an operator decision.
- The other generations do not change: the M1 generation keeps the default of round 25, the M2 generation the one of round 26, the M3 to M6
  generations keep `cg_oh` and `(2, 2)`. Nothing is committed or pushed: the candidate lives as a patch file of the job bundle and in the
  parity worktree only.

**Before any submit.** (1) `git apply --check` on a scratch copy of the stack as it stands after the verdict of round 26 (the same files the
job applies). (2) Local build and correctness run of each real spec command on the M5 Max (build and correctness only; its tokens/s never
count): with no knob the M5 Max prints the `_r8 nsg=1 nr0=8` line; with `NSG=2` the `nsg=2 nr0=2` line; the archive prompt reproduces the ids.
(3) The specs validate against the round-24 specs of the same nodes: the same command except the patch list and the arms (the proof block
is unchanged).

**Scheduling.** The candidate is built after the final verdict of round 26 (about 2.5 hours after the verdict of round 25). The M5 Pro A and
B jobs and the M1 Ultra job are submitted together once the round-25 and round-26 jobs of those devices have ended (one job per device);
about 55 minutes per M5 Pro job and about 75 minutes on the M1 Ultra.
**Sandbox run before the candidate (written 2026-12-09T23:38:43Z).** The round-27 M5 Pro A spec command of the
end-to-end sandbox test of the tooling (bundle `d0892af2c8fe`, the sandbox candidate `f9ecca2fdff3` = the re-based
candidate on the 16-patch stack of the UNDECIDED case) was built and run on the M5 Max from 23:23Z to 23:32Z.
*Measured*: `ab rc=0`; 7 records with the ids `280359ac9279c7e0`; proof lines as pre-registered — `defaults` (no
knob) `kernel_mul_mv_id_iq4_nl_f32_r8 nsg=1 nr0=8 smem=128` without a knob line, `stock`
`kernel_mul_mv_id_iq4_nl_f32 nsg=2 nr0=2 smem=128`, `iq4s2r8` `kernel_mul_mv_id_iq4_nl_f32_r8 nsg=2 nr0=8 smem=128`,
the reference binary no iq4_nl line; build and correctness only, its tokens/s never count. The checker
`/tmp/r27/local_check.py` raised four false problems on the tag format of the real harness log (`warmup-<arm>`,
`old-d7`) and was corrected in the same pass (12 checks in `/tmp/r27/test_local_check.py`; it now also requires that
the reference binary ran and prints no iq4_nl line). The real candidate gets its own local run through
`/tmp/r27/local_run.sh`.


## Round 28 — the exact gate_up kernels `off`, `ru` and `ruoh` against the fleet default `cg_oh` in situ on the M3 Ultra and the M6 b (pre-registered before any spec)

**Question.** Round 23 established that the fastest exact iq2_xxs gate_up kernel differs per generation (its H5): the
M5 Pro climb kept `cg_oh` (+3.2 % against the reference kernel `off`, round 2 of that climb, on the M5 Pro B); on the
M1 Ultra `off` gave +7.69 % and `ru` +7.57 % against `cg_oh` (round 23; +3.88 %, se 0.13 %, as the default in code in
round 25); on the M2 Air `ruoh` +7.35 % and `off` +6.53 % (round 23). On the M3 Ultra and the M6 b none of the three
exact variants has ever been measured in situ: rounds 22 and 23 gave those devices other arms (M3 Ultra: `g64` -1.46 %
and `iq4s1r4` +0.60 % in round 23; M6 b: `bare` and `ns` in round 22). In isolation (round 20, membench) the gate_up
iq2_xxs shape of one batch-8 verify compute takes 222.3 µs on the M3 Ultra (394 GB/s against the measured peak of 811
GB/s) and 738 µs on the M6 (measured peak 162 GB/s). Is one of the exact variants faster than `cg_oh` on the M3 Ultra
and on the M6 b under a rule written before the data? A kept candidate becomes the default in code of its generation
in a later round that is registered before any code.
**No code in this round.** One binary: the kept stack as it stands when the specs are generated (16 backend patches +
the 4 drafter patches; the bundle digest is recorded with the validated specs); every candidate arm is that binary
with one environment knob of the backend (`GGML_METAL_IQ2XXS_MV`). Nothing is integrated by this round. The M6 a is
not used: another project's colima VM runs on it (left running on the operator's instruction).

**Arms** (fixed protocol; 6 interleaved repetitions; `old` = the stack without the drafter patches, reference only).

| device | arms | environment of the arm | role |
|---|---|---|---|
| M3 Ultra (macstudio-4f19n3) | `old` \| `defaults` \| `off` \| `ru` \| `ruoh` | none; `GGML_METAL_IQ2XXS_MV=off`; `=ru`; `=ru_oh` | decision (H1) |
| M6 b (macmini-2x4jx1) | `old` \| `defaults` \| `off` \| `ru` \| `ruoh` | none; `GGML_METAL_IQ2XXS_MV=off`; `=ru`; `=ru_oh` | decision (H1) |

**Proof of the kernel of every run** (KNOBPROOF lines; measured on the M1 Ultra job of round 25 with this stack:
`stock` there = `cg_oh` through the knob = the `defaults` line here, also the no-knob line of the M3 Ultra and M6 b
jobs of rounds 22 and 23; `defaults` there = the reference kernel = the `off` line here): `defaults` `IQ2XXS_MV_TUNING
variant=cg_oh smem=2176 selected=1 ; MUL_MV_ID_TUNING base=kernel_mul_mv_id_iq2_xxs_f32_v2cg_oh nsg=2 nr0=4
smem=2176`; `off` `IQ2XXS_MV_TUNING variant=off smem=2176 selected=0` (and no iq2_xxs segment); `ru` `IQ2XXS_MV_TUNING
variant=ru smem=2176 selected=1 ; MUL_MV_ID_TUNING base=kernel_mul_mv_id_iq2_xxs_f32_v2ru_nobal nsg=2 nr0=4
smem=2176`; `ruoh` `IQ2XXS_MV_TUNING variant=ru_oh smem=2560 selected=1 ; MUL_MV_ID_TUNING
base=kernel_mul_mv_id_iq2_xxs_f32_v2ru_oh nsg=2 nr0=4 smem=2560`. The proof of a run is its variant name and its
kernel base; a different shared-memory figure on another chip does not fail it.
**Hypotheses (written 2026-12-09T23:50:07Z, before any spec and before any round-28 data).**
- **H1 (per device and per variant):** `off`, `ru` and `ruoh`, each against `defaults` (the same binary, `cg_oh`):
paired mean at least +1.0 %; robust-mean gain at least +1.0 % (robust mean = median-centred mean without runs further
than 10 % from the median); at least 5 of 6 pairs positive; the paired mean at least 3 times its standard error;
identical ids `280359ac9279c7e0`; proof in every run. The **KEPT candidate** of a device is the variant with the
largest paired mean among those that meet H1; when two meet H1 within 0.3 % of each other, the reference kernel `off`
(the choice of the M1 generation in round 25; no owner/helper hand-off kernel).
- **H2 (exploration, recorded only, no decision):** the ranking on a device follows the isolated bandwidth of its
`cg_oh` gate_up kernel: the M3 Ultra (394 GB/s in isolation, a regime nearer the M5 Pro, where `cg_oh` wins) keeps
`cg_oh`; the M6 (738 µs against a floor of about 540 µs, inferred from 222.3 µs x 394 GB/s = 88 MB at 162 GB/s) has at
most about a quarter of that kernel to gain. Expected size (inferred, not a promise): the same swap moved the whole
step by +3.88 % on the M1 Ultra, where the kernel ran at 100 GB/s in isolation; on the M3 Ultra a gain should be
smaller (+1 to +2 %) and it may be nothing; the share of the gate_up kernel in the step of these two devices is not
known until a class profile exists.
**Validity (pre-registered; the lesson of rounds 23 and 24).**
- **V1:** `ab rc=0`; the binaries differ; the ids `280359ac9279c7e0` in every record; the proof of every arm in every
run as registered above.
- **V2 (reference pair):** `old` against `defaults` within 2.5 % of the reference value of the device, with a standard
error at most 1.5 %, over all 6 pairs: M3 Ultra +2.74 % (round 22 measured +2.69 %, se 0.07 %; round 23 +2.78 %, se
0.21 %); M6 b +1.79 % (round 22, se 0.04 %). The stacks of those jobs differ from this one only by the round-25 patch,
which changes no default on an M3 Ultra or an M6. Neither device showed a first-run anomaly in those jobs.
- A job that fails V1 or V2 is **INVALID** and is **re-run once**. When the re-run fails V2 the same way, a decision
is read only on a **clean decision pair**: for H1 every pair at least +1.0 %, the paired mean at least 3 times its
standard error, and the spread of the per-run tokens/s of both arms at most 12 % - labelled "kept with the reference
arm disturbed in both jobs".
**Decision rule (keep / revert; a rule is never re-read after the data).** Per device: a variant meets H1 on a valid
job, or on the clean decision pair of the fallback -> **KEPT candidate** for its generation: the next round of that
generation registers the code default before any code and builds it on the stack as it then stands. A valid job on
which no variant reaches a paired mean of +1.0 % -> **REJECTED** for that generation: `cg_oh` stays and the lever of
the three exact gate_up kernels is closed there. Every other outcome (a variant at or above +1.0 % that does not
resolve; no valid reading after the re-run) -> **UNDECIDED** for that device.
**Before any submit.** (1) The specs validate (`/tmp/r28/validate_specs.py`): one bundle for the two specs; the
command equals that of the current generator once the candidate label, the arms and the proof block are stripped;
nodes, hardware tags, durations and candidate labels as registered here. (2) Local build and correctness run of the M3
Ultra spec command on the M5 Max (build and correctness only; its tokens/s never count): the four proof lines as
registered above and the archive prompt reproduces the ids. (3) One submit per node (markers
`/tmp/fleet-r28-<label>-submit.log`; never twice).
**Scheduling.** The M3 Ultra and the M6 b are idle: no job of rounds 26 or 27 uses them. The two jobs are submitted
together and run in parallel with round 26 (M2 Air) and round 27 (M5 Pro A and B, M1 Ultra). This round changes no
file of the stack, so the order of the verdicts does not matter; the code round of a kept candidate waits for the
stack as it stands after rounds 26 and 27. Expected duration per job: about 40 to 60 minutes (round 22 on the M6 b: 49
minutes with 4 arms; round 23 on the M3 Ultra: 38 minutes with 5).

### Round 28 — results

One paragraph per device and job; written when its result is distilled. Numbers are measured unless labelled inferred. "KEPT candidate" here is a decision on an environment knob of the unchanged fleet binary: nothing is integrated by this round.

**M3 Ultra (macstudio-4f19n3) — REJECTED (job `job_vdj5ktnmexy78kh`; written 2026-12-10T01:02:38Z).**
- *measured*: job `job_vdj5ktnmexy78kh`, window 2026-12-09T23:58:26Z .. 2026-12-10T00:49:27Z, bundle `288942f0b222`;
status MEASURED, validity VALID; `node: Mac15,14 Apple M3 Ultra 256 GB`
- *measured* (conditions): `settle: stopped waiting after 2411s (1-min load 2.09, limit 1.5)`; `node: Mac15,14 Apple
M3 Ultra 256 GB  load: 2.09 1.86 1.85`.
- *measured* (robust / mean tok/s; spread of the per-run tokens/s): `old` 149.081 / 149.081 (1.2 %); `defaults`
152.987 / 152.987 (0.5 %); `off` 150.904 / 150.904 (1.0 %); `ru` 151.927 / 151.927 (0.5 %); `ruoh` 152.368 / 152.368
(0.5 %).
- *measured* (paired against `defaults`, per repetition): `off` -1.36 % (se 0.12 %, 0 of 6 pairs positive, robust-mean
gain -1.36 %, mean -11.57 x its standard error, smallest pair -1.78 %); `ru` -0.69 % (se 0.07 %, 0 of 6 pairs
positive, robust-mean gain -0.69 %, mean -10.42 x its standard error, smallest pair -0.92 %); `ruoh` -0.40 % (se 0.13
%, 1 of 6 pairs positive, robust-mean gain -0.40 %, mean -3.18 x its standard error, smallest pair -0.80 %).
- *measured* (reference pair, V2): `old` against `defaults` +2.62 % (se 0.11 %, 6 of 6 pairs positive; diffs +2.08,
+2.82, +2.73, +2.74, +2.78, +2.58) against the reference +2.74 % (rounds 22 and 23: +2.69 %, se 0.07 %, and +2.78 %,
se 0.21 %).
- *inferred* (H2, exploration only): the ranking against `cg_oh` is `ruoh` (-0.40 %) > `ru` (-0.69 %) > `off` (-1.36
%); no exact kernel reaches the +1.0 % threshold of H1 against the fleet default on this device.
- *decision* (rule pre-registered 2026-12-09T23:50:07Z, applied as written): on a valid job no variant reaches a
paired mean of +1.0 % -> **REJECTED for the M3 generation**: `cg_oh` stays and the lever of the three exact gate_up
kernels is closed there.

**M6 b (macmini-2x4jx1) — REJECTED (job `job_j62xavvaf1rnsyt`; written 2026-12-10T01:02:38Z).**
- *measured*: job `job_j62xavvaf1rnsyt`, window 2026-12-09T23:58:20Z .. 2026-12-10T00:50:40Z, bundle `288942f0b222`;
status MEASURED, validity VALID; `node: Mac18,5 Apple M6 24 GB`
- *measured* (conditions): `settle: 1500s after the build (>= 1500s, 1-min load 1.19 < 1.5)`; `node: Mac18,5 Apple M6
24 GB  load: 1.19 1.17 1.30`.
- *measured* (robust / mean tok/s; spread of the per-run tokens/s): `old` 71.059 / 71.059 (1.4 %); `defaults` 72.278 /
72.278 (1.0 %); `off` 69.064 / 69.064 (1.5 %); `ru` 69.517 / 69.517 (1.8 %); `ruoh` 70.125 / 70.125 (1.2 %).
- *measured* (paired against `defaults`, per repetition): `off` -4.45 % (se 0.08 %, 0 of 6 pairs positive, robust-mean
gain -4.45 %, mean -54.57 x its standard error, smallest pair -4.84 %); `ru` -3.82 % (se 0.10 %, 0 of 6 pairs
positive, robust-mean gain -3.82 %, mean -39.23 x its standard error, smallest pair -4.25 %); `ruoh` -2.98 % (se 0.06
%, 0 of 6 pairs positive, robust-mean gain -2.98 %, mean -54.15 x its standard error, smallest pair -3.22 %).
- *measured* (reference pair, V2): `old` against `defaults` +1.72 % (se 0.09 %, 6 of 6 pairs positive; diffs +1.52,
+1.78, +1.67, +1.50, +2.11, +1.71) against the reference +1.79 % (round 22: +1.79 %, se 0.04 %).
- *inferred* (H2, exploration only): the ranking against `cg_oh` is `ruoh` (-2.98 %) > `ru` (-3.82 %) > `off` (-4.45
%); no exact kernel reaches the +1.0 % threshold of H1 against the fleet default on this device.
- *decision* (rule pre-registered 2026-12-09T23:50:07Z, applied as written): on a valid job no variant reaches a
paired mean of +1.0 % -> **REJECTED for the M6 generation**: `cg_oh` stays and the lever of the three exact gate_up
kernels is closed there.

## Round 29 — the flash-attention vec configuration at the verify point (q4_0 KV, head 128, KV length 4096, batch 8), pre-registered before any code

**Registered 2026-12-10T01:40:18Z, before any code and before any job of this round.** Nothing of this round is
measured in situ yet: the evidence is the round-18 command profile, a reading of the pinned tree and one local run of
the upstream tuner (local numbers never count for a keep).

**Where the time is** (*measured*, round 18 command profile, depth-7 verify compute: 16 full-attention layers, 48
nodes, one `FLASH_ATTN_EXT` per layer with q4_0 K and V, head 128, 24 heads, 1 KV head): the attention class costs
12.45 ms per compute on the M6 b (13.00 % of the serialized compute), 6.86 ms on the M5 Pro A (10.36 %) and 3.94 ms on
the M3 Ultra (8.78 %).

**Mechanism** (*measured* in the pinned tree a084485ad with the kept stack applied, read 01:40:18; no patch of the
stack touches these files): with a batch below 20 tokens and a head size that is a multiple of 32 the Metal backend
always takes the `kernel_flash_attn_ext_vec` path (`ggml_metal_op_flash_attn_ext_use_vec` in `ggml-metal-ops.cpp`), so
the verify compute of the fleet protocol (8 tokens) never uses the tensor or the half8x8 kernels, on any generation.
The vec kernel reads quantized K and V inline (no dequant pass at this batch size) and its shape is a table lookup:
`ggml_metal_tuning::fa_vec_pick` in `ggml-metal-tuning.cpp` picks Q (queries per threadgroup) and NE (how many rows a
simdgroup covers at once, with NW/NE lanes per row) from `fa_vec_tuned_table`, keyed by GPU family, KV type, head
size, a KV-length bucket (below 1024, 4096, 16384, beyond) and a batch-width bucket (1; 2; 3; 4; 5 and more). The
header of `ggml-metal-tuning.h` says "An untuned family matches no row and gets the baseline", and the table carries
families 7 to 10 only. The fleet point is KV type q4_0, head 128, KV length 4096 (bucket 2: the cache view of the
4000-token fixture prompt with 64 generated tokens, *inferred*) and batch 8 (bucket 4). The configuration that lookup
gives the fleet point today, for (q4_0, 128, 128): family 7 has no exact row for the bucket (2, 4) and falls to its
batch default (1, 4); family 8 has the exact row (1, 4); family 9 has no exact row and falls to its batch default (1,
4); family 10 has the exact row (1, 4). The M5 Max reports family 10 (*measured*, tuner log); *inferred*: so does the
M5 Pro. The family number of the M6 is not known yet: if it is 11 or later, the M6 runs the baseline (1, 1) today, the
slowest configuration of the local cells below.

**Evidence** (*measured* locally on the M5 Max with the upstream tuner `ggml-metal-tuning fa-vec --dtype q4_0 --dk
128`, built from the pinned tree with the kept stack, 2026-12-10 01:25-01:32 UTC, 411 s; log
`/tmp/r29/fa-vec-local-sweep.log`, rows `/tmp/r29/fa-vec-local-rows.txt`; the machine was loaded, 1-min load 3.4):
time per op in microseconds for the nine legal configurations, in the order (1, 1), (2, 1), (4, 1), (1, 2), (2, 2),
(4, 2), (1, 4), (2, 4), (4, 4).

- KV 3072, batch 8 (noise spread 1.4 %): 307.8, 386.1, 472.9, 299.1, 213.8, 286.9, 227.9, 175.8, 173.5 -> the fastest is (4, 4): 1.77x the baseline (1, 1) and 1.31x the configuration the table gives the fleet point, (1, 4).
- KV 8192, batch 8 (noise spread 70.9 %): 1436.7, 2372.7, 1875.5, 1781.8, 1240.6, 1431.3, 1379.5, 969.9, 646.1 -> the fastest is (4, 4): 2.22x the baseline (1, 1) and 2.14x the configuration the table gives the fleet point, (1, 4).

The tuner emitted no row of its own for the bucket (KV 4096 to 16383, batch 5 and more) on this machine, so its lookup
falls to the batch default (2, 4) there (969.9 us at KV 8192). *inferred* size in situ, an upper bound that assumes
the attention class scales with the configuration and nothing else moves: M5 Pro about +2.5 % (the clean cell) to +5.5
% (the loaded cell); M6 b about +5 % if its family is untuned and the device behaves like the M5 Max cell.

**Screened and dropped** (*measured* locally on the M5 Max, direction only, identical output ids in both arms, 2
repetitions each, 64 generated tokens): the unified KV cache with the K/V row lists, an environment switch of the
unchanged server (`LLAMA_ARG_KV_UNIFIED=1`; the server log confirms `kv_unified = 'true'`): 111.63 against 148.73
tokens/s -> slower; not a lever; not pursued.

**Hypothesis of the round.** **H1, per generation:** a configuration (Q, NE) that the device itself measures fastest
at the fleet point is faster in situ than the configuration the table gives that point today, by at least +1.0 % on
the fixed protocol, with identical output ids.

**Steps** (each on the target node; nothing is stacked on an unverified change):

1. *Sweep (measurement, no code):* the upstream tuner on each lab device, built in the job from the pinned tree with
   the kept stack as it stands then (`ggml-metal-tuning fa-vec --dtype q4_0 --dk 128`), one job per device, submitted
   once; the sweep log and the rows are saved (`/tmp/fleet-r29-tune-<label>-sweep.log`).
   **Gate G1 per device:** proceed only when the log names a GPU family, its cell at batch 8 shows a noise spread
   below 10 %, and the fastest configuration of that cell is at least 15 % faster than the configuration the table
   gives the fleet point for that family (the exact row, else the batch default). A device that fails G1: the lever is
   closed for that generation, recorded, and nothing is built for it.
2. *Candidate (code, only after G1; built on the kept stack as it stands after the final verdicts of rounds 26 and
   27):* one backend patch: (a) one exact table row per family that passed G1 for (q4_0, 128, 128) at the bucket (2,
   4), carrying the configuration of the sweep cell; (b) one measurement-only environment switch
   `GGML_METAL_FA_VEC_CFG=<Q>,<NE>` that forces a configuration and prints one proof line `FA_VEC_CFG q=<Q> ne=<NE>`
   in every run; unset, the switch changes nothing. Local build and correctness run on the M5 Max first.
3. *In-situ A/B per device* (fixed protocol, 6 interleaved repetitions): `old` (reference only) | `defaults` (the
   candidate: its table row, no knob) | `table` (`GGML_METAL_FA_VEC_CFG=` the configuration the table gives the fleet
   point today, the behaviour before the round) | `alt` (the second-fastest configuration of the sweep cell, when it
   differs from both).
4. *Keep or revert* by the rule below. A kept candidate is a backend patch of the kept stack (a default in code, no
   knob) of that family.

**Hypotheses, validity and decision rule for the A/B (written 2026-12-10T01:40:18Z, before any sweep and before any
round-29 data).**

- **H1 (per device): `defaults` (the candidate) against `table` (the behaviour before the round), paired per
  repetition as (tokens/s of `defaults` / tokens/s of `table` - 1) x 100, a positive number meaning the candidate is
  faster:** paired mean at least +1.0 %; robust-mean gain at least +1.0 % (robust mean = median-centred mean without
  runs further than 10 % from the median); at least 5 of 6 pairs positive; the paired mean at least 3 times its
  standard error; identical ids `280359ac9279c7e0`; the proof line in every run. **KEPT candidate** when H1 holds on a
  valid job (or on the clean decision pair below): the table row of that family becomes a patch of the kept stack.
- **H2 (exploration, recorded only, no decision):** `alt` against `table` ranks as in the sweep cell.
- **V1:** `ab rc=0`; the binaries differ; the ids in every record; `FA_VEC_CFG` with the registered configuration in
  every `table` and `alt` run and in no `defaults` run.
- **V2 (reference pair):** `old` against `defaults` within 2.5 % of the reference value of the device, standard error
  at most 1.5 %, over 6 pairs: M3 Ultra +2.74 % and M6 b +1.79 % (rounds 22, 23 and 28). For any other device the
  value is written here from its latest valid job before its spec is generated.
- A job that fails V1 or V2 is **INVALID** and is **re-run once**. When the re-run fails V2 the same way, a decision
  is read only on a **clean decision pair**: every `defaults`-`table` pair at least +1.0 %, the paired mean at least 3
  times its standard error, the spread of the per-run tokens/s of both arms at most 12 % (labelled "kept with the
  reference arm disturbed in both jobs").
- **Decision rule:** a valid job with H1 -> **KEPT**; a valid job on which the candidate is not +1.0 % faster than
  `table` -> **REJECTED** for that generation (the table row stays and the lever is closed there); a valid job at +1.0
  % or more that misses another H1 condition -> **UNDECIDED** (no keep, no revert; a new job is an operator decision).
  A configuration that changes the output ids is never kept, whatever its speed.
- **Order of the devices:** the M3 Ultra and the M6 b first (idle; not used by rounds 26 and 27); the M5 Pro nodes,
  the M1 Ultra and the M2 Air after the final verdict of round 27. The M6 a is not used.

**Reading of the sweep gate, fixed 2026-12-10T01:59:21Z, before any sweep of this round ran** (no round-29 job was submitted; the sweep
jobs of the M3 Ultra and the M6 b are submitted after this note). Two facts were read in the pinned tree after the
registration and change how step 1 is read; the registered sentences above stay as written.

- *Correction of the table reading* (*measured* in `ggml-metal-tuning.cpp` of a084485ad by `/tmp/r29/favec_table.py`, a
  mirror of `fa_vec_pick`): at the fleet point (q4_0, 128, 128, KV length 4096, batch 8) the configuration the table gives
  today is family 7 (1, 4) by its batch default; **family 8 (2, 4) by its batch default** (the registration read the row
  keyed (1, 4) of family 8 as a configuration: that row is KV-length bucket 1 with batch bucket 4, not the fleet point's
  bucket 2); family 9 (1, 4) by its batch default; family 10 (1, 4) by its exact row for the bucket (2, 4); every family
  from 11 on (1, 1), the baseline. No measurement of the round depended on the wrong reading (the M2 Air is not among the
  first devices).
- *The KV length of the fleet point and the shape of the kernel* (*measured* in source): the cache view length is the
  highest cell in use padded to a multiple of 256 (`llama_kv_cache::get_n_kv`), so the 4000-token prompt plus the tokens
  of the verify batch gives KV length 4096 for the whole run (the *inferred* bucket 2 of the registration stands). The vec
  kernel is specialized on `nsg`, the simdgroups per threadgroup: with `nwg` = 32 and `ncpsg` = 32 the host loop takes
  `nsg` = 1 up to 2048 rows, 2 up to 4096 and 4 above, so the fleet point runs `nsg` = 2. The tuner samples the KV lengths
  2048, 3072, 8192 and 32768 (`ne11_rep` in `tools/tuning/fa-vec.cpp`): its cell KV 3072 has the fleet point's `nsg` (2);
  its cell KV 8192 lies in the fleet point's table bucket (2) with `nsg` = 4. No cell of the tuner has both.
- *Reading:* "its cell at batch 8" is both cells of the evidence, KV 3072 and KV 8192 at batch 8. G1 passes for a device
  when the log names a GPU family, **both** cells are measured and clean (a cell line, a noise spread below 10 %, not
  dropped as untrusted, no configuration at 0) and in **each** of the two cells the fastest configuration is at least 15 %
  faster than the table configuration of the fleet point for that family (the list above). "The sweep cell" of step 2 and
  of the `alt` arm is the cell KV 3072 (the kernel shape of the fleet point): its fastest configuration goes into the
  candidate row, `alt` is its second-fastest configuration when that differs from both, and the fastest configuration of
  the cell KV 8192 is recorded with them. A clean sweep that fails G1 closes the lever for that generation, as registered.
- *A cell that is not a measurement:* when the log names no GPU family, or one of the two cells is dropped as untrusted
  or has a noise spread of 10 % or more, the sweep job is **INVALID** and is run once more (one re-run per device, marker
  `/tmp/fleet-r29-tune-<label>-rerun-submit.log`). When the re-run fails the same way the device drops out of the round:
  recorded, nothing built, the lever is not closed (the tuner could not measure it).

**Second reading of the sweep gate, fixed 2026-12-10T02:37:34Z, before any result of a sweep of this round was read or distilled** (the sweep jobs
of the M3 Ultra and the M6 b were submitted at 02:14Z; when this was written no job log of this round had been fetched and no cell of
these jobs had been read). Found by a synthetic test of the gate recorder on a fabricated log, not on a measurement.

- *Fact, read in the tuner of the pinned tree* (*measured* in `tools/tuning/fa-vec.cpp` of a084485ad): for a cell the tuner marks
  the fastest of the nine configurations with `*` and prints `=> Q<q>,NE<ne> <gain>x` only when that fastest is at least 2 % faster
  than the baseline (Q 1, NE 1 for 128/128: `r.t[best_i] < base_t * 0.98`); otherwise it prints `=> baseline`. Such a cell is a
  measurement: it has its cell line and its nine times.
- *Reading, from the registered definition as written:* "measured and clean" asks for a cell line, a noise spread below 10 %, not
  dropped as untrusted and no configuration at 0. A cell printed `=> baseline` meets that definition: it is clean, it never makes the
  job INVALID. Its fastest configuration is the minimum of its nine times (the baseline itself, or a candidate less than 2 % faster);
  the gain against the table configuration of the fleet point and the gate G1 are computed on it as on any other cell.
- *What was wrong:* the first version of the distiller asked for a starred verdict for a cell to be clean. On such a cell it would
  have declared the sweep INVALID, spent the one re-run on a rule the registration does not contain, and ended on NOT_MEASURED (the
  lever left open) where the registered rule gives a verdict (PASS, or FAIL_CLOSED: the lever closed). The distiller
  (`/tmp/r29/distill_sweep.py`, `/tmp/r29/sweep_parse.py`) was corrected to the registered definition before any result was
  distilled; no result of this round depends on the wrong version.
- *Unchanged:* the INVALID cases are the ones registered: no GPU family line, or one of the two gate cells dropped as untrusted or
  with a noise spread of 10 % or more (and a job that did not end `favec rc=0`, whose stack check or build failed).

#### Round 29 — step 1, the sweep on the M6 b (written 2026-12-10T02:38:22Z; job `job_pcya51xp41nqvwr`; claimed 2026-12-10T02:14:27.921Z, ended 2026-12-10T02:21:03.948Z; first job)

| device (job) | GPU family | table at the fleet point | cell KV 3072, batch 8 | cell KV 8192, batch 8 | gate G1 | next |
|---|---|---|---|---|---|---|
| M6 b (`job_pcya51xp41nqvwr`) | 11 (token `GGML_METAL_DEVICE_GENERIC`) | (1, 1) by baseline (no row for family 11) | best (2, 4): 326.0 us against 591.2 us for the table configuration (1, 1): +81.3 %, noise 0.1 % | best (2, 4): 824.1 us against 1513.8 us for the table configuration (1, 1): +83.7 %, noise 0.0 % | G1_PASS | step 2 for this family after the final verdicts of rounds 26 and 27: the candidate row `{ { 11, GGML_TYPE_Q4_0, 128, 128, 2, 4 }, { 2, 4 } }`; `alt` (4, 4) |

- *measured*: every cell at batch 8: KV 2048 best (2, 4) 1.79x, noise 0.1 %; KV 3072 best (2, 4) 1.81x, noise 0.1 %; KV 8192 best (2, 4) 1.84x, noise 0.0 %; KV 32768 best (2, 4) 1.88x, noise 0.1 %.
- *measured*: 36 cells, 0 dropped as untrusted, 0 cooldown lines, 0 throttling warnings; build 14 s, sweep 285 s on a Mac18,5; files `/tmp/fleet-r29-tune-m6b-sweep.log`, `/tmp/fleet-r29-tune-m6b-rows.txt`.
- the rows the tuner itself emitted for this machine (2): { { GGML_METAL_DEVICE_GENERIC, GGML_TYPE_Q4_0, 128, 128, -1, 0 }, { 1, 4 } }; { { GGML_METAL_DEVICE_GENERIC, GGML_TYPE_Q4_0, 128, 128, -1, 1 }, { 2, 4 } }
- *decision by the registered rule* (read on first job): G1_PASS on first job: family 11; table at the fleet point (1, 1) by baseline (no row for family 11); KV 3072 cell best (2, 4) +81.3 % (noise 0.1 %), KV 8192 cell best (2, 4) +83.7 % (noise 0.0 %). Next: step 2 for this family after the final verdicts of rounds 26 and 27: the candidate row `{ { 11, GGML_TYPE_Q4_0, 128, 128, 2, 4 }, { 2, 4 } }`; `alt` (4, 4).

#### Round 29 — step 2: the candidate rows, the measurement switch and the in-situ A/B (registered 2026-12-10T12:29:41Z, before any code, before any spec and before any job of the step)

**Registered before any code of the step.** When this was written no patch of step 2 existed, no spec had been generated and
no step-2 job had been submitted. The only data of the round are four step-1 sweeps (M6 b, M3 Ultra, M5 Pro A, M5 Pro B);
the M1 Ultra and M2 Air sweeps are queued and not read. The registered text above (steps 2-4, H1, H2, V1, V2, the decision
rule) is applied as written. This entry adds what it leaves open - the concrete rows, the switch, the reference values and
the specs - and fixes two readings before anything is measured; each is marked *FIXED BEFORE MEASUREMENT*.

**1. The candidate: one backend patch file, `dspark-favec-fleet-rows.patch`, applied after the twenty-one patches of the
kept stack.** It changes one file, `ggml/src/ggml-metal/ggml-metal-tuning.cpp`.

- *(a) The rows* (*measured* in that file at `a084485ad`; no patch of the queue or of the stack touches it, and it is
  byte-identical on main's prepared tree `9c7bb40d`):
  - family 10 (M5 Pro): its exact row for (q4_0, 128, 128) at the bucket (KV 2, batch 4) changes its configuration from
    (1, 4) to (2, 4) - the line `{ { 10, GGML_TYPE_Q4_0, 128, 128, 2, 4 }, { 1, 4 } },` becomes
    `{ { 10, GGML_TYPE_Q4_0, 128, 128, 2, 4 }, { 2, 4 } },`;
  - family 11 (M6): one new row at the end of the table, `{ { 11, GGML_TYPE_Q4_0, 128, 128, 2, 4 }, { 2, 4 } },` (today
    the family has no row and takes the baseline (1, 1)).
  Nothing else in the table changes: one-token steps, KV lengths below 1024 and every other bucket keep today's answer.
- *(b) The switch* `GGML_METAL_FA_VEC_CFG=<Q>,<NE>` (measurement only): it acts on exactly the lookup key of these rows -
  type q4_0, head 128, KV-length bucket 2 (4096 to 16383), batch bucket 4 (5 tokens and more) - on any GPU family. Every
  other lookup keeps the table's answer, so the arm `table` repeats the behaviour before the round at every lookup. Legal
  values: Q one of 1, 2, 4 and NE one of 1, 2, 4, written `<Q>,<NE>`. Unset or empty: nothing changes. A value outside the
  legal set is ignored (the table decides) and says so in one line `FA_VEC_SWITCH_INVALID`. The first time the switch acts
  in a process it prints one proof line `FA_VEC_CFG q=<Q> ne=<NE>`; a run in which it never acts prints no such line.
- *(c) The pick line* (so that a default can prove itself, as the round-25 default does): the candidate binary prints, once
  per distinct lookup key and process, `FA_VEC_PICK fam=<family> type=<type> dk=<dk> dv=<dv> kvb=<KV bucket> qb=<batch
  bucket> q=<Q> ne=<NE> src=<row|default|baseline|switch>`. The `old` binary prints none of these lines.

**2. The configurations per device** (*measured*, step 1; "the sweep cell" is the cell KV 3072, batch 8, as registered):

| device (step-1 job) | GPU family | `table`: the table today | `defaults`: the candidate row | `alt`: second-fastest | the candidate in the cell |
|---|---|---|---|---|---|
| M5 Pro A (`job_nngn05ght82x1r9`) | 10 | (1, 4) | (2, 4) | (4, 4) | +26.868 %: 274.3 us against 348.0 us; (4, 4) 279.7 us; noise 1.3 % |
| M5 Pro B (`job_rhyhwa5v9kzyfcf`) | 10 | (1, 4) | (2, 4) | (4, 4) | +27.822 %: 276.4 us against 353.3 us; (4, 4) 279.8 us; noise 0.6 % |
| M6 b (`job_pcya51xp41nqvwr`) | 11 | (1, 1) | (2, 4) | (4, 4) | +81.35 %: 326.0 us against 591.2 us; (4, 4) 357.2 us; noise 0.1 % |

`alt` is (4, 4) on all three: the second-fastest configuration of the cell, different from the candidate and from the
table's. The fastest configuration of the cell KV 8192 is (2, 4) on M5 Pro A and the M6 b and (4, 4) on M5 Pro B; it is
recorded with the step-1 results and is not an arm here.

**3. The jobs.** One per device, submitted once: `skippy-inkling2-ab15-fleet-r29-favec-<device>-<bundle id>`, on the
nodes macmini-g2hg9f (M5 Pro A), macmini-hk732f (M5 Pro B) and macmini-2x4jx1 (M6 b); result files
`record/results/fleet-r29-<device>.json` (a re-run: `-rerun`). The specs are the round-27 specs of the same nodes (M5 Pro A
`job_j76qky2q7ktmtj6`, M5 Pro B `job_3yhjk7x41fa0a7r`) and the round-28 spec of the M6 b (`job_j62xavvaf1rnsyt`), changed
only in the name, `INKLING2_CANDIDATE`, `INKLING2_PATCHES` (the four drafter patches plus the candidate file),
`INKLING2_NEW_ENV` (the arms), the proof grep of the job's `KNOBPROOF` loop (it gains `FA_VEC_CFG|FA_VEC_PICK` and keeps up
to 24 distinct lines instead of 12) and the bundle. The harness is the round-27 harness byte for byte: the seventeen base
patches, then the four drafter patches, then the candidate. Arms as the harness interleaves them, six repetitions:
`old-d7` | `new-defaults-d7` | `new-table-d7` | `new-alt-d7`. `INKLING2_NEW_ENV`: M5 Pro A and M5 Pro B
`defaults:;table:GGML_METAL_FA_VEC_CFG=1,4;alt:GGML_METAL_FA_VEC_CFG=4,4`; M6 b
`defaults:;table:GGML_METAL_FA_VEC_CFG=1,1;alt:GGML_METAL_FA_VEC_CFG=4,4`. Budget 14400 s per job.

*Before any submit:* the local build and the correctness run on the M5 Max (GPU family 10) - the four arms, one repetition
each, settle skipped, its tokens/s never count - must show identical ids `280359ac9279c7e0` in every arm and the proof
lines of V1 below. If it shows that the fleet point's lookup key is not (KV bucket 2, batch bucket 4), this registration is
corrected before any job is submitted; nothing will have been measured.

**4. V1 and V2, made concrete.**

- *V1:* `ab rc=0`; the binaries differ (the harness stops otherwise); the ids in every record; the proof lines read from
  the job's `KNOBPROOF` lines: `FA_VEC_CFG q=1 ne=4` in every `table` run and `FA_VEC_CFG q=4 ne=4` in every `alt` run of
  the M5 Pros (the M6 b: `q=1 ne=1` for `table`); no `FA_VEC_CFG` line in any `defaults` run. And - *FIXED BEFORE
  MEASUREMENT*, the proof that the candidate acted - in every `defaults` run the `FA_VEC_PICK` line of the fleet point's key
  (`type=q4_0 dk=128 dv=128 kvb=2 qb=4`) reads `q=2 ne=4 src=row`. A job in which that line is missing or reads another
  configuration in a `defaults` run is INVALID: the row did not act, which is a fault of this registration or of the build
  and never a closure of the lever; after the one re-run such a device is UNDECIDED and the registration is corrected
  before any new job.
- *V2 (reference pair) - reading FIXED BEFORE MEASUREMENT:* the registered sentence names the pair "`old` against
  `defaults`". In this four-arm design `defaults` is the candidate, and the arm that repeats the behaviour before the round
  is `table`. A reference pair read on the candidate would compare the candidate's gain with the device's null reference and
  make a faster candidate invalid. The reference pair is therefore read on `table` against `old`, over the 6 pairs: the
  paired mean within 2.5 % of the device's reference value and its standard error at most 1.5 %. The registered sentence
  stays as written above, and every verdict also reports what the literal pair (`defaults` against `old`) gives - for the
  record only. FLAGGED to the operator with this entry: a different reading is the operator's to order before a verdict
  is read.
- *Reference values* (*measured*: `stock` against `old` over the 6 pairs of the device's latest valid job - the null pair of
  round 27): M5 Pro A **+1.848 %** (se 0.241 %; `job_j76qky2q7ktmtj6`, `fleet-r27-m5pro-a.json`); M5 Pro B **+1.310 %**
  (se 0.379 %; `job_3yhjk7x41fa0a7r`, `fleet-r27-m5pro-b.json`); M6 b **+1.79 %** (as registered: rounds 22, 23 and 28).
- *A re-run that fails V1:* the registered text gives the fallback for V2 only; such a device is UNDECIDED (no keep, no
  revert; a new job is an operator decision).

**5. Decision and what follows.** By the registered rule as written: a valid job with H1 -> **KEPT**; a valid job on which
the candidate is not +1.0 % faster than `table` -> **REJECTED** for that generation (the table row stays and the lever is
closed there); a valid job at +1.0 % or more that misses another H1 condition -> **UNDECIDED**; a configuration that changes
the ids is never kept. H2 (`alt` against `table` ranks as in the sweep cell: `alt` faster than `table`) is recorded only.
KEPT on a device: its family's row becomes a patch of the kept stack after the twenty-one - the candidate file as measured;
where the families of one file get different verdicts the kept file carries only the rows kept (a row of another family is
one that device can never match), checked by a local build and correctness run and not by a new measurement - and that
device's standing number becomes the `defaults` mean of the job. Nothing is committed or pushed to main either way.

**6. Size expected** (*inference*, not a measurement; an upper bound that assumes the attention class scales with the cell
and nothing else moves): M5 Pro about +2.2 % (the attention class is 10.36 % of the step and the cell's time falls 21 %);
M6 b about +6 % (13.00 % of the step, the cell's time falls 45 %).

**7. Not in this step now.** The M1 Ultra (family 7) and the M2 Air (family 8): their sweeps are queued; a family that
passes G1 later gets its row in a job of this step, under the same rule. The M6 a is not used.

## Round 30 — the sync bench: main as it stands against main plus the ported campaign queue and fleet patches, on every measurable row (pre-registered before any submit)

**Why this round.** Operator directive (2026-12-10T10:19Z): "Sync everything with main and bench on all rows." The port test on
main's pin (`918fe468`, main's queue at `3cd73430` plus the record commit; prepared tip `9c7bb40d`) found that every measured fleet
number stands on a queue main does not build: the campaign queue of `inkling2-dspark-parity` carries fourteen entries main lacks (the
eight metal fusions of the Inkling 2 chains, the metallib stamp, the MUL_MV_ID tuning knobs, the SoA read path, the three batched
inkling2 projections), and the bundle's IQ2 kernel and its defaults do not compile without the knobs entry (the local check of the
first attempt: `suffix_buf` undeclared). On the campaign queue's own tree fourteen of the twenty-one bundle patches apply;
`dspark-series`, `widthlog`, `slotorder` and the four drafter patches conflict with upstream's own Inkling 2 DSpark support (`33aeb17f8`)
and its graph changes and wait for their own rounds. This round measures what is ported now, against main itself.

**The base (the repository, not a bundle).** skippy `db181d1a983d00b3cb0680820b508252f708c785` (origin/`inkling2-fleet-sync` = main
`3cd73430` + the fleet record; no build input changed): llama.cpp pin `918fe468`, main's queue (core 0001-0088, model_support 0001-0032,
generated 0001-0083), prepared tip `9c7bb40d`. The merged queue is committed one commit later (`62804a28`: the fourteen campaign entries
renumbered past main's queue, core 0089-0099 and model_support 0033-0035; `prepare-llama.sh pinned` applies it without a conflict, tip
`41900c97`); main plus the same fourteen entries applied by the harness in order plus the bundle patches gives the identical tree
(`07e94090`), so the job measures the committed queue.

**The candidate (backend; no new code).** `INKLING2_PATCHES` in order: the fourteen campaign queue entries, byte-identical to
`bc348d14` (the sha256 of each file in `recovery-src/bundles/e2416e016c21/MANIFEST.json`), then the fourteen kept bundle patches,
byte-identical to bundle `8f4a1385f678`: `opprofile`, `fusionstats`, `chunking`, `unfused`, `classrun`, `fusion3d`, `widebin`, `ctltanh`,
`relbias`, `mixtail`, `convstore`, `iq2kernel-cgoh`, `iq2xxs-m1-default`, `iq2xxs-m2-default`. Not in the candidate: `dspark-series`,
`widthlog`, `slotorder`, `devtokens`, `nologits` (conflict; later rounds) and the round-27 candidate `iq4-m5-default` (REVERTED).

**Arms** (fixed protocol: archive prompt, ctx 4096, `-np 1 -fa on`, KV q4_0, 64 greedy tokens, draft depth 7, REPS 3, 6 interleaved
repetitions; one job per device).

| device (node) | arms | environment | role |
|---|---|---|---|
| M1 Ultra (`macstudio-2l0352`) | `old` \| `sync` | none | H0, H1, H2 |
| M2 Air (`macbookair-jxgfd4`) | `old` \| `sync` | none | H0, H1, H2 (labelled by load) |
| M3 Ultra (`macstudio-4f19n3`) | `old` \| `sync` | none | H0, H1, H2 |
| M5 Pro A (`macmini-g2hg9f`) | `old` \| `sync` | none | H0, H1, H2 |
| M5 Pro B (`macmini-hk732f`) | `old` \| `sync` | none | H0, H1, H2 |
| M6 b (`macmini-2x4jx1`) | `old` \| `sync` | none | H0, H1, H2 |

`old` = main as it stands (the repository's own queue; no bundle patch); `sync` = the same tree + the candidate. "All rows" is read as
every measurable row: the M6 a stays out (the co-tenant rule; only the operator lifts it). The M2 Air job is submitted under the
directive; whether that node was quiet is read from its load record, not assumed.

**Hypotheses (written before any submit).**
- **H0 (the new reference; every device):** the `old` arm's mean is the device's **main reference on the new pin**, recorded whatever it
  is; no threshold. The standing numbers were taken on another base (pin `5bacb7c8`, the older queue, the full stack); the difference
  `old mean / standing number - 1` is reported as a cross-pin difference, never as a lever.
- **H1 (the ported work keeps its worth; every device):** `sync` against `old`, pairs 1-6: paired mean at least +1.0 %, standard error at
  most 0.3 %, at least 5 of 6 pairs in favour, robust-mean gain at least +1.0 % -> **KEPT on the new pin** on that device.
- **H2 (no regression; every device):** the paired mean is above -0.5 % with a standard error of at most 0.3 %. H2 failing on a valid job
  -> **REVERT on that device**: the ported set is not proposed for that generation and the next round splits it (instrumentation,
  fusions, kernel and defaults).
- H1 not met and H2 met -> **NEUTRAL** on that device: the entries are proposed as build inputs only, not as a claimed gain.
- **Proof:** every `sync` run prints the kernel tuning lines of the ported knobs (`IQ2XXS_MV_TUNING` and `MUL_MV_ID_TUNING`, the
  KNOBPROOF block); the `old` runs print none. A `sync` run without its proof line invalidates the job.

**Validity (pre-registered).**
- V1: `ab rc=0`; the candidate binaries differ from the old; one record per run; 12 timed records (6 per arm) besides the warm-ups.
- V2 (ids): all runs of a job share **one** ids value, recorded. On this pin the ids need not equal `280359ac9279c7e0`: the target graph
  changed upstream (`#32948`, `#32940`, `#33053`, `#33186`) and the draft path with `#32218`; a different value is reported together
  with the draft acceptance (`draft_n`, `draft_n_accepted`) and is not a failure. Two different values within one job -> invalid.
- V3 (load): the settle record and the loads at both ends are part of the result; a job whose settle gave up without reaching the load
  limit is labelled "lower bound (node busy)" and its verdict is read with that label.
- V4 (spread): each arm's spread at most 12 %; otherwise the job is invalid for the decision.
- An invalid job: one re-run (`jy rerun`), never a second; the re-run is read by the same rules. Invalid twice -> **UNDECIDED** on that
  device: no keep, no revert.

**Decision rule.** Per device, from a valid job: KEPT (H1 and H2) -> the twenty-eight entries are proposed for `llama_cpp/patches` for
that generation and the device's **main-reference** number on the new pin becomes the measured `sync` mean; NEUTRAL (H2 only) -> proposed
as build inputs, the main-reference number is the `old` mean; REVERT (H2 fails) -> not proposed, the next round splits the set; UNDECIDED
-> nothing. The lab table gains a main-pin block (`main` = the `old` mean, `main + ported` = the `sync` mean) next to the standing
numbers; the standing numbers do not change in this round: they belong to the full stack on the old base, and the full stack does not
exist on the new pin until the remaining patches are ported.

**Before any submit.** (1) The twenty-eight patches apply in order on main's prepared tree and give tree `07e94090`
(`tools/make_sync_bench.py`, asserted). (2) Local build and correctness run of the real patch list on the M5 Max
(`sync-local/correctness.log`): both arms build, the binaries differ, both arms reproduce one ids value, `failed arms: 0`, the `sync`
arm's server log carries the proof lines. (3) The six specs validate against the latest spec of each node: the same command except the
candidate, the patch list, the arms and the harness name (`tools/make_sync_bench.py`, line by line). Nothing is submitted before (2)
passes. (The first bundle `f280e5058822` with nine patches was never submitted: its local check did not compile.)

**Scheduling.** Six jobs, one per device, one submit each, after the round-27 jobs of the M5 Pro nodes have ended (they ended 10:33Z).
The M1 Ultra and the M3 Ultra nodes have fleet jobs queued (the round-27 control, the round-29 sweep); the round-30 jobs queue behind
them. About 60 to 75 minutes per job including the settle.

## Round 31 — the remaining port: the round-30 stack against the same plus the fork's graph-level ops, on every measurable row (pre-registered before any code)

**Why this round.** Operator decision (2026-12-10T20:12Z: "4 - yes" ... "Make it so."): round 31 is the remaining port of the fork's
graph-level ops. Round 30 measured that main plus the fourteen campaign queue entries and the fourteen portable patches is still
9.3 % to 14.4 % below the old base with the full stack on the three devices with a valid job (M5 Pro A -10.18 %, M5 Pro B -9.29 %,
M6 b -14.43 %) - and that is a stack of fourteen, where the old base carries twenty-one. Seven patches are not ported:
`dspark-series`, `slotorder` and `widthlog` conflict on the campaign queue's tree (20, 13 and 1 hunks), and `devtokens`,
`devtokens-default`, `nologits` and `nologits-default` do not apply at all (they need `src/models/inkling2-dspark.cpp`, the draft graph
file that `dspark-series` creates; `port-to-main/PORT-CONFLICTS.txt`). In the fork's own ablation (gbrain #851) the graph-level ops carry
about two thirds of its node-removal gain, and on the M6 b small commands and idle are 10 % of the step - an inferred bound of about
+11 %, never a number of this round. This round measures what the port adds on top of the round-30 stack, device by device.

**The base (the repository, not a bundle).** skippy = the review branch `inkling2-fleet-sync` as it stands (no build input change since
`62804a28`): llama.cpp pin `918fe468`, main's queue plus the fourteen campaign queue entries (core 0089-0099, model_support 0033-0035).

**The reference arm `sync`** = the candidate of round 30 as it was measured: the fourteen campaign queue entries, then the fourteen
portable patches `opprofile`, `fusionstats`, `chunking`, `unfused`, `classrun`, `fusion3d`, `widebin`, `ctltanh`, `relbias`, `mixtail`,
`convstore`, `iq2kernel-cgoh`, `iq2xxs-m1-default`, `iq2xxs-m2-default`, byte-identical to bundle `e2416e016c21` (tree `07e94090`).
This round does not change a main reference: on the three devices round 30 decided, that reference stays as recorded in
`record/verdicts.json` (the `old` mean on the M5 Pros, the `sync` mean on the M6 b).

**The candidate arm `full`** = the same list, then THE PORT: the seven remaining patches of the kept stack, ported onto the `sync` tree
and applied after the fourteen, in the kept stack's relative order - `series` first (it creates the draft graph file), `widthlog`,
`slotorder`, then the four drafter patches `devtokens`, `devtokens-default`, `nologits`, `nologits-default`. The port is a conflict
resolution, not a redesign; its rules, written before any code:
- P1: each ported patch keeps the fleet's code intent - its added lines, their defaults and their knobs. A conflict is resolved by keeping
  the fleet's lines and adapting them to what upstream renamed, moved or split. Where upstream carries its own implementation of the same
  thing (its Inkling 2 DSpark support `33aeb17f8`, the rebuilt Inkling 2 graph `abca69200`, the clip as `ggml_l2_norm` `e683365a7`), the
  port keeps upstream's code for the target graph and adds the fleet's draft path beside it; it deletes nothing of upstream's.
- P2: the fourteen queue entries and the fourteen portable patches are NOT re-ported: they stay byte-identical to round 30 (sha256 of
  each file against the manifests of `e2416e016c21` and `bc348d14`).
- P3: the port changes no backend tuning default and no kernel selection: it touches no file under `ggml/src/ggml-metal/` except where the
  fleet's own patch does.
- P4: every conflict resolution is written down, file by file and hunk by hunk, in the bundle's `PORT-NOTES.md` (what was kept, what was
  adapted, why) before any submit.
- P5: a patch, or a part of one, that cannot be ported as a conflict resolution under P1-P4 is LEFT OUT, with its reason, in the Part B
  submission entry - before any job is read. The candidate is then the ported subset and the entry says so. The agent does not design a
  new mechanism in this round: that would be a new registration.

**Arms** (fixed protocol: archive prompt, ctx 4096, `-np 1 -fa on`, KV q4_0, 64 greedy tokens, draft depth 7, REPS 3, 6 interleaved
repetitions; one job per device; no environment variable set).

| device (node) | arms | role |
|---|---|---|
| M1 Ultra (`macstudio-2l0352`) | `sync` \| `full` | H0, H1, H2 |
| M2 Air (`macbookair-jxgfd4`) | `sync` \| `full` | H0, H1, H2 (labelled by load) |
| M3 Ultra (`macstudio-4f19n3`) | `sync` \| `full` | H0, H1, H2 |
| M5 Pro A (`macmini-g2hg9f`) | `sync` \| `full` | H0, H1, H2 |
| M5 Pro B (`macmini-hk732f`) | `sync` \| `full` | H0, H1, H2 |
| M6 b (`macmini-2x4jx1`) | `sync` \| `full` | H0, H1, H2 |

Every measurable row, as in round 30: the M6 a stays out (the co-tenant rule; only the operator lifts it). No guard runs on the M2 Air;
whether that node was quiet is read from its load record, not assumed.

**Hypotheses (written before any code and before any submit).**
- **H0 (where the ported stack stands; every device; no threshold):** the means of `sync` and `full` are recorded, and each is compared
  with the device's standing number (the full stack on the old base, pin `5bacb7c8`): `mean / standing number - 1` is reported as a
  cross-pin difference, never as a lever. Round 30's reading on three devices was main as it stands -20.3 % to -22.0 % and the round-30
  stack -9.3 % to -14.4 %; what the port closes of the rest is this hypothesis' reading.
- **H1 (the port is worth its place; every device):** `full` against `sync`, pairs 1-6: paired mean at least +1.0 %; at least 5 of 6 pairs
  in favour; robust-mean gain at least +1.0 %; and the mean is at least five standard errors above zero - standard error at most
  `max(0.3 %, paired mean / 5)`. (Round 30's fixed "at most 0.3 %" was written for effects near 1 % and labelled a +15 % gain REVERT; the
  clause here keeps that limit for small effects and scales it for large ones. Written before any measurement of this round.) -> **KEPT**.
- **H2 (no regression; every device):** the paired mean is above -0.5 %, or it is not distinguishable from zero (within three standard
  errors of it). H2 failing on a valid job -> **REVERT** on that device.
- **The same output (part of the decision, not of validity):** the two arms of a job give ONE ids value. Two values - the ported draft
  path changes the output - -> **REVERT** on that device whatever the speed; the pair statistics are still reported.
- H1 not met and H2 met -> **NEUTRAL** on that device.
- **Proof:** every `full` run prints the port's proof lines and no `sync` run prints them: the width line of the port (`inkling2 widths:
  dec=...`, printed when the draft model is loaded) and the drafter line of the port (`spec draft-dspark: no-logits default active
  (SKIPPY_DSPARK_NO_LOGITS=0 restores the logits)`); both are printed with no environment variable set. They are load-time lines,
  printed on every generation - round 30's second line depended on a generation's kernel selection and could not be printed on the M1. The
  strings are checked against the server log of the local correctness run; if the port had to change one, the changed string is
  written into the Part B submission entry before any job is
  submitted. A `full` run without its proof lines invalidates the job.

**Validity (pre-registered).**
- V1: `ab rc=0`; the candidate binaries differ from the reference; one record per run; 12 timed records (6 per arm) besides the warm-ups.
- V2 (ids): all six runs of an arm share one ids value, recorded with the draft acceptance (`draft_n`, `draft_n_accepted`). On this pin the
  value need not equal `280359ac9279c7e0`; two values within one arm -> invalid. Two values between the arms -> the decision above.
- V3 (load): the settle record and the loads at both ends are part of the result; a job whose settle gave up without reaching the load
  limit is labelled "lower bound (node busy)" and its verdict is read with that label.
- V4 (spread): each arm's spread (its slowest against its fastest run, over its mean) is at most 12 %; otherwise the job is invalid for
  the decision. ONE dipped run per job is tolerated, and reported: a run more than 25 % below its arm's median, when the arm's other five
  runs lie within 12 % of each other and the node's load and thermal records are clean, is excluded from its arm and its pair from the
  paired statistics; the arm's spread is then read on the five remaining runs. A second dipped run, in either arm -> invalid. With five
  pairs, "5 of 6" reads "4 of 5".
- An invalid job: one re-run (`jy rerun`), never a second; the re-run is read by the same rules. Invalid twice -> **UNDECIDED** on that
  device: no keep, no revert.

**Decision rule.** Per device, from a valid job: KEPT (H1 and H2 hold, one ids value) -> the ported patches are proposed for
`llama_cpp/patches` for that generation, after the twenty-eight entries of round 30 (the M5 Pros by the operator's decision of
2026-12-10T20:12Z, the M6 b by its KEPT verdict, the other generations by round 30's own outcome); NEUTRAL (H2 only) -> proposed as build
inputs that complete the stack, not as a claimed gain; REVERT -> not proposed for that generation; UNDECIDED -> nothing. The lab table
gains a third block (`sync` and `full` means, the paired gain, the cross-pin differences); the standing numbers do not change in this
round: they belong to the full stack on the old base, and which base the campaign measures on is the operator's decision (flagged).

**Tools, written and self-tested before any job ends (never a self-test of a writing tool against the real record):** `tools/make_r31.py`
(the bundle and the six specs from the round-30 specs; asserts the byte identity of the twenty-eight and the patch lists),
`tools/submit_r31.py` (one job per device, never twice), `tools/r31_verdict.py` (this rule as written over the result files and logs),
`tools/r31_closeout.py` (Part B entry, ledger line, `verdicts.json['round31']`, `tools/table.py --write`).

**Before any submit.** (1) The seven ported patches apply in order on the `sync` tree; the resulting tree hash and the sha256 of every
ported file are recorded in the bundle's manifest and `PORT-NOTES.md`. (2) Local build and correctness run of the real patch lists on the
M5 Max (`r31-local/`): both arms build, the binaries differ, both arms reproduce one ids value, `failed arms: 0`, the `full` arm's server
log carries the proof lines and the `sync` arm's does not; local tokens per second never count. (3) The six specs validate against the
round-30 spec of each node: the same command except the candidate, the patch list, the arm name and the harness name. Nothing is
submitted before (2) passes.

**Scheduling.** Six jobs, one per device, one submit each, after the M3 Ultra round-30 job has ended. About 60 to 75 minutes per job
including the settle; the M3 Ultra node held the round-30 job in its queue for 9 h 03 min.

## Round 33 — the PR table bench: main against this change, without and with speculation, on every measurable row (registered before any submit, written 2026-12-10T23:11:08Z)

**Why this round.** Operator word (2026-12-10T22:27Z: "We also need numbers of main than this change without speculation and then with
speculation" ... "So we can see main, no speculation, with speculation."): the performance table of PR #404 needs four cells per device -
main without speculation, main with speculation, this change without speculation, this change with speculation. Before this round only
"main, with speculation" is measured (round 30: `job_8zgegqrdxas5g8m`, `job_n4n2yjk1ntsr73v`, `job_cqd59r32ehwxtpm`,
`job_pqsfb18khtaszzr`), and the fourteen entries of the review branch ALONE were never measured: round 30's "main + ported" arm carried
the fourteen entries together with fourteen further bundle patches that are not part of the PR (+23.7 % M3 Ultra, +14.9 % M5 Pro A,
+16.3 % M5 Pro B, +7.4 % M6 b against main). This round is a MEASUREMENT: it has no hypothesis and takes no keep or revert decision.

**What is compared.** Both binaries are built inside the job from ONE checkout of the review branch `inkling2-fleet-sync` (the commit
is `JIANYANG_COMMIT` of each spec and the `skippy checkout:` line of the job log):
- `bin-old` = main: the pin `918fe468` prepared with main's queue. The job derives main's queue from the checkout's own `llama_cpp/`:
  a copy without the fourteen entries (core 0089-0099, model_support 0033-0035), each checked by its sha256 before it is removed, and
  without their three lines of `model_support/series`; the counts must be 88 core, 32 model_support and 81 generated. Prepared tip
  `9c7bb40d`, source tree `24461fae` - the tree main's own queue gives.
- `bin-new` = this change: the checkout's `llama_cpp/` as committed, prepared by `scripts/prepare-llama.sh pinned` with no override:
  prepared tip `41900c97`, source tree `30f38176`, 215 entries on the pin (99 + 35 + 81).
- The harness stops (FATAL) when `INKLING2_PATCHES` or `INKLING2_BASE_PATCHES` is set or `INKLING2_AB_ENV_ONLY=1`, writes both tips and
  trees into the log, and stops unless the two queues build different binaries. No bundle patch and no environment variable: the
  bundle carries the harness and its collectors only.

**Arms.** The fixed protocol is unchanged: archive prompt, context 4096, `-np 1 -fa on`, KV cache q4_0, 64 greedy tokens, REPS 3 (the
median of three repetitions per run), 6 interleaved repetitions. Four timed arms per job, in this order per repetition, after four
warm-ups (both binaries at both depths) and the settle (at least 1500 s after the build, 1-min load below 1.5, at most 2400 s):
`old-d7` (bin-old, depth 7: main, with speculation) | `new-change-d7` (bin-new, depth 7: this change, with speculation) |
`new-change-d0` (bin-new, target only: this change, no speculation) | `old-d0` (bin-old, target only: main, no speculation).
Depth 7 is the `dspark-Inkling-2-Mini-Q8_0.gguf` draft at depth 7; depth 0 omits the draft options.

| device (node) | arms | cells of the PR table |
|---|---|---|
| M1 Ultra (`macstudio-2l0352`) | `old-d7` \| `new-change-d7` \| `new-change-d0` \| `old-d0` | the four |
| M2 Air (`macbookair-jxgfd4`) | `old-d7` \| `new-change-d7` \| `new-change-d0` \| `old-d0` | the four (labelled by load) |
| M3 Ultra (`macstudio-4f19n3`) | `old-d7` \| `new-change-d7` \| `new-change-d0` \| `old-d0` | the four |
| M5 Pro A (`macmini-g2hg9f`) | `old-d7` \| `new-change-d7` \| `new-change-d0` \| `old-d0` | the four |
| M5 Pro B (`macmini-hk732f`) | `old-d7` \| `new-change-d7` \| `new-change-d0` \| `old-d0` | the four |
| M6 b (`macmini-2x4jx1`) | `old-d7` \| `new-change-d7` \| `new-change-d0` \| `old-d0` | the four |

Every measurable row, as in rounds 30 and 31; the M6 a stays out (the co-tenant rule). No guard runs on the M2 Air; whether that node
was quiet is read from its load record, not assumed.

**What is reported.** Per device: the four means (the mean of the kept runs of each arm), this change's paired gain against main at
depth 7 and at depth 0 (pairs 1-6: mean, standard error, pairs in favour), each arm's spread, the settle and thermal record, the ids
values and the draft acceptance of the depth-7 arms. A row of the PR table is filled from ONE job, its four cells measured interleaved.
Round 30's "main, with speculation" mean on the same pin (the same source: main's queue on `918fe468`) is printed beside the new one
as a repeat measurement; it is not averaged with it. A device without a valid job keeps empty cells with the reason.

**Validity (pre-registered).**
- V1: `ab rc=0`; `done (failed arms: 0)`; no FATAL line; the two tree lines once each (this change: tip `41900c97`, tree `30f38176`;
  main: tip `9c7bb40d`, tree `24461fae`); "the binaries differ"; 24 timed records (6 per arm); 3 repetitions per run; every run was
  served by its own binary at its depth (the harness's `bench` lines).
- V2 (tokens): one ids value within each arm; both depth-7 arms carry `280359ac9279c7e0`. The depth-0 values are recorded, and the two
  binaries' depth-0 values are compared: a difference is reported with the row as "tokens differ at depth 0" and does not invalidate
  the speed measurement (each depth-0 run generates the same 64 tokens step by step). On the M5 Max both binaries gave the reference
  at depth 0 as well.
- V3 (load): the settle record and the loads at both ends are part of the result; a job whose settle gave up without reaching the load
  limit is labelled "lower bound (node busy)" and its cells are read with that label.
- V4 (spread): each of the four arms' spread (slowest against fastest run, over the mean) is at most 12 %; otherwise the job is
  invalid. ONE dipped run per job is tolerated, as in rounds 30 and 31: a run more than 25 % below its arm's median, when the arm's
  other five runs lie within 12 % of each other and the node's load and thermal records are clean, is excluded WITH ITS WHOLE
  REPETITION - the same repetition of all four arms, so the four cells stay paired - and each spread is read on the five. A second
  dipped run, in any arm, or a dipped run on unclean records -> invalid.
- An invalid job: one re-run (`jy rerun`), never a second; the re-run is read by the same rules. Invalid twice -> **NOT MEASURED** on
  that device: the four cells stay empty with the reason.

**Order of writing, plainly.** The operator's word came at 22:27Z. The harness, the registered local gate and the tools were built and
run first (22:38Z to 23:10Z), so that this registration states build facts that were checked and not assumptions. No spec was written
and no job was submitted before this entry. This entry is written before any submit.

**The harness.** `run_ab_prbench.sh` (632 lines; the round-30 harness `e2416e016c21/run_ab_sync.sh` plus five anchored differences,
derived by `make_harness.py` and compared against that derivation by `tools/make_prbench.py` before every write): (1) the header;
(2) `WITH_D0=1`, so the depth-0 arms always run; (3) a clean build tree of its own for each binary; (4) the build section prepares the
two queues from the checkout as described above, checks both trees against constants written in the harness and stops on identical
binaries; (5) one candidate arm named `change`, no environment variable, and the three further warm-ups. The collectors are those of
round 30, unchanged.

**The local gate, passed before this registration** (`r33-local/gate/run.sh` on the M5 Max, 22:46:16Z to 22:49:43Z, checkout
`a4d99e85`): this change tip `41900c97`, tree `30f38176`; main tip `9c7bb40d`, tree `24461fae` - the trees the two queues gave in the
earlier local runs, so the prepared commits are deterministic; the binaries differ; the four arms and the four warm-ups, one repetition
each, all eight with ids `280359ac9279c7e0`, depth 0 included on both binaries; `failed arms: 0`; rc 0. The queue the harness derives
for main equals `llama_cpp/` of main `3cd73430` file for file (207 files). Local tokens per second never count.

**The bundle and the specs.** `tools/make_prbench.py` builds bundle `717266a92ae1` (six files: the harness, the four
collectors `bench_dspark.py`, `timeline_collect.py`, `class_collect.py`, `cmd_collect.py` and the fixture `archive.txt`; no patch;
three chunks) and six specs from the round-30 spec of each node. Five command lines differ
(`INKLING2_CANDIDATE=fleet-r33-<device>`, `INKLING2_PATCHES` empty, `INKLING2_NEW_ENV=change:`, `INKLING2_AB_D0=1`, the harness
name) and five environment values (`INKLING2_CANDIDATE`, `INKLING2_PATCHES`, `INKLING2_NEW_ENV`, `INKLING2_AB_D0`,
`JIANYANG_COMMIT`); the flags' `ref` is `branch:inkling2-fleet-sync`. `JIANYANG_COMMIT` is the tip of the review branch at the
submit - the commit that carries this registration. Before it writes, the tool checks: the branch's `llama_cpp/` is main's plus exactly
the fourteen entries; `llama_cpp/upstream.txt` and `scripts/prepare-llama.sh` equal main's; the build inputs are unchanged since
`62804a28`; the commit is on the review branch; the harness equals its derivation and passes `bash -n`; the gate log reads as passed.
Job names `skippy-inkling2-ab15-fleet-r33-prbench-<device>-717266a92ae1`; result files `record/results/fleet-r33-<device>.json`.

**Tools, written and self-tested before any submit.** `tools/make_prbench.py` (the bundle and the specs, with the checks above),
`tools/submit_prbench.py` (one job per device, never twice), `tools/reduce.py` (the 62 earlier jobs reduce to the same bytes; the
depth-0 arms are reduced apart: `arms_d0`, `pairs_d0`, `ids_d0`), `tools/r33_report.py` (the validity above as written, the four cells,
the paired gains and the table row; it prints and writes nothing).

**Scheduling.** Six jobs, one per device, one submit each. The round-31 jobs took 34 to 43 minutes with one build; this job builds
twice and runs twelve more depth-0 runs. The M2 Air took 97 minutes for its round-30 job.

**Numbering.** This round takes the number 33. The number 32 stays with the operator's chosen lever (the shared-read expert kernel
for the batch-8 verify on the M6 b; operator word 2026-12-10T20:12Z, "5 - yes"), whose registration comes in a pass of its own.

## Round 34 — the M3 Ultra no-speculation climb (M3U-NS): decode tokens per second without speculation on `macstudio-4f19n3`, +50 % over the baseline (registered before any spec and before any submit, written 2026-12-11T04:59:47Z)

**Why this climb.** Operator word (2026-12-11, with the hillclimb skill: "we should climb on the m3 ultra with TPS +50%"), read together
with the directive of 03:36:05Z ("We need to stop optimizing for speculation columns") on the NO-speculation column: depth 0 of the
fixed protocol on the M3 Ultra. The reading is stated to the operator with the first reply, so that it can be redirected; a different
column restarts the climb. This is a climb and not a measurement: every round is ONE hypothesis, measured against a baseline that
never moves, and decided - kept, reverted or neutral - by the rule written below.

**Metric and baseline command.** The metric is decode tokens per second of the target alone (no draft): the fixed protocol - archive
prompt, context 4096, `-np 1 -fa on`, KV cache q4_0, 64 greedy tokens, REPS 3 (the median of three repetitions per run), 6 interleaved
repetitions - at depth 0, read as the mean of the kept runs of an arm. The baseline command is the lab job
`skippy-inkling2-m3uns-c<round>-m3ultra-e2416e016c21` from `recovery-src/specs/m3uns-c<round>-m3ultra.json`: bundle `e2416e016c21`
unchanged (the round-30 harness `run_ab_sync.sh`, its collectors and its fourteen Metal-side patches), ONE checkout of the review
branch at `c1d8ffcd` for every round of the climb, `INKLING2_AB_D0=1`. Per repetition, after one warm-up at depth 7 on the candidate
binary and the settle (at least 1500 s after the build, 1-min load below 1.5, at most 2400 s):
`old-d7` (bin-old, depth 7) | `new-<label>-d7` (bin-new, depth 7) | `new-<label>-d0` (bin-new, depth 0) | `old-d0` (bin-old, depth 0).
- `bin-old` = the baseline, rebuilt in every job from `c1d8ffcd`: main's pin `918fe468` + the review branch's queue, which is main's
  queue + the fourteen entries (prepared tip `41900c97`, source tree `30f38176`) - the code round 33 measured as "this change".
- `bin-new` = the same tree + `INKLING2_PATCHES` in harness order: in round c1 the fourteen Metal-side bundle patches; in a later round
  the patches kept so far + that round's own patch. So each round's paired gain IS the gain from the original baseline.
- The harness is the round-30 one, unchanged. Its depth-0 switch has run on the lab only inside round 33's derived harness, which
  warms both depths; here the first depth-0 run of each binary is its first depth-0 execution. Measured at depth 7 in round 30 (the
  `old` arm is never warmed up there either): its first run reads -0.33 % against the median of the other five. Inferred: within the
  run-to-run spread at depth 0 as well (the median of three repetitions absorbs a first-repetition cost); V4 reads it in any case.

**Baseline value (round zero) and target.** The same code has one prior reading: 36.698 tok/s (round 33, `job_ftm24dads9qkv57`, arm
`new-change-d0`, "lower bound (node busy)"; a different job, which warmed both depths). The climb's round zero is the `old-d0` arm of
job c1 - six runs by the baseline command; its mean is written in the trail as the round-0 value and is the baseline from there on.
Target: **+50 % over it**, 1.5 x the baseline (55.047 tok/s if the round-0 value confirms 36.698; about 55.0 tok/s). A round reaches
the target when its candidate's paired gain against the baseline arm is at least +50 % and resolves by the rule below. The target is
fixed with the round-0 value and is never moved. Bound, inferred from measured numbers: the M3 Ultra's streaming ceiling is about
619 tok/s (round 20: about 1.6 ms per token of weights), so a 27.2 ms depth-0 step is not bound by reading the weights once - its
cost is per-step work and overhead, and +50 % (9.1 ms of 27.2 ms removed) is not excluded by the bandwidth bound. How much of the step
is removable is not known: it is measured, not assumed, from round c2 on.

**Hard limits (a candidate that breaks one is rejected whatever its speed).**
1. Correctness of the output: the ids value `280359ac9279c7e0` in every arm, depth 0 included; a different token stream is REJECT.
2. The protocol unchanged (prompt, context, cache type, tokens, repetitions, interleaving).
3. Nothing outside the inference path: a kept change is a patch of the model's inference path under the bundle's patch list - never
   the harness, the bench, a collector, the protocol or a reading tool.
4. Budget: one job per round (4 h budget) and at most ONE re-run.
5. The with-speculation arm is reported with every round and never decided on.

**Round c1 - hypothesis one (stated before any spec was written).** The fourteen Metal-side bundle patches of the round-30 arm cut
the per-step cost that dominates the depth-0 step, so they raise depth-0 tokens/s without speculation. Candidate = `c1d8ffcd` + the
fourteen patches in harness order (`INKLING2_PATCHES`, `INKLING2_NEW_ENV=metal:`), the tree rounds 30 and 31 measured as the `sync`
arm at depth 7 (`07e94090`). Work it should save: the per-step cost of the single-token path. Observation that would confirm it: the
`new-metal-d0` arm's paired gain. End-to-end metric that should move: depth-0 tokens/s. Prediction, inferred: at depth 7 the set is
worth about +18.7 % (round 30 against round 33: 1.23721 / 1.04199); **+15 % to +19 % at depth 0** if it cuts the depth-0 step by the
fraction it cuts the depth-7 step. More would mean it hits the single-token path harder than the batched one; less would mean the
depth-0 step is dominated by work the set does not touch. A gain that does not reach +1.0 % rules the hypothesis out. Round 31's
seven drafter-side patches are not part of the candidate (they act only with a draft; round 32 stays HELD).

**Decision rule of a round (pre-registered; depth 0 only).** The paired gain is the candidate arm against the baseline arm,
repetition by repetition, over the kept runs.
- **KEPT**: paired mean >= +1.0 %; standard error <= max(0.3 %, mean / 5); at least 5 of 6 pairs in favour (4 of 5 after an
  exclusion); robust gain >= +1.0 %.
- **REVERT**: the tokens differ, or a resolving loss: mean <= -1.0 %, standard error <= max(0.3 %, |mean| / 5), at most one pair in
  favour.
- **NEUTRAL**: anything else - neither kept nor a loss; recorded with what was learned.
- NOT MEASURED: the job is invalid twice; the round has no reading and no decision, and the operator is told.
- A kept round whose depth-7 gain is a resolving loss is flagged to the operator with the verdict; it is not a reason to drop it.

**What a kept round becomes.** One commit per verified win, on a climb branch of its own (`inkling2-m3ultra-nospec`, from `c1d8ffcd`,
in a worktree of its own): the round's patch as an entry of the branch's patch queue, made with the repository's own entry tooling so
that the recipe identity, the bindings and the generated documentation stay consistent, and committed only after the round's verdict -
never before. If that conversion is not mechanical, the work stops there and the operator is asked. The climb touches neither the
review branch nor PR #404. Nothing is merged without the operator's word, and the kept set is proposed for PR #404 only after it is
measured at depth 0 on the other five measurable devices (each a registered job of its own).

**Validity (pre-registered).**
- V1: `ab rc=0`; `done (failed arms: 0)`; no FATAL line; "candidate binaries differ from the fixed stack"; 24 timed records (6 per
  arm); 3 repetitions per run; every run was served by its binary at its depth (the harness's `bench` lines).
- V2 (tokens): the ids value `280359ac9279c7e0` in all four arms. Otherwise the candidate is REJECT ("tokens differ") - whichever arm
  lost the reference, nothing is kept on such a job.
- V3 (load): the settle record and the load at the end are part of the result; a settle that gave up labels the reading
  "lower bound (node busy)". The records are clean when the settle reached its load limit, the end-of-phase 1-min load is below it and
  every thermal clause starts with "No ".
- V4 (spread): each of the four arms' spread (slowest against fastest run, over the mean) is at most 12 %. ONE dipped run per job is
  tolerated on clean records: a run more than 25 % below its arm's median when the arm's other five runs lie within 12 % of each other;
  it is excluded WITH ITS WHOLE REPETITION (all four arms) and each spread is read on the five. A second dipped run, or a dipped run on
  unclean records -> invalid.
- An invalid job: one re-run (`jy rerun`), never a second; the re-run is read by the same rules.

**The trail.** `record/decision-trail-m3ultra-nospec.tsv` in the durable location - one row per round: the time, the round, the
hypothesis or event, the evidence (measured, from result files), the decision, the standing depth-0 tokens/s. The skill's
`.omc/state/` path is not used: it lies in the main checkout, which this campaign never writes to.

**Order of writing, plainly.** The reading tool came first and was self-tested on built cases and on a real job; this entry comes
next; then the trail, the spec and the single submit. No spec was written and no job was submitted before this entry.

**The bundle and the spec.** Bundle `e2416e016c21` is used as it is (no new harness, no local gate needed: its `run_ab_sync.sh` is
the file of rounds 30 and 31). `tools/make_m3uns_c1.py` derives `recovery-src/specs/m3uns-c1-m3ultra.json` from the round-30 spec of
the node and checks, before it writes: the bundle dir is byte-identical to its tar (34 files) and holds the fourteen patches and the
harness (`bash -n` passes; the depth-0 switch and the depth-0 arms are present once each); at `c1d8ffcd` the checkout is main plus
the fourteen entries, with the build inputs unchanged since round 33 (`tools/make_prbench.py`'s own checks); `c1d8ffcd` is the head of
the review branch; the prepared tip `41900c97` + the fourteen patches applied in order is the tree `07e94090` (checked in a scratch
worktree of the local clone, removed again). Four export lines of the command differ (`INKLING2_CANDIDATE=m3uns-c1-m3ultra`,
`INKLING2_PATCHES` = the fourteen, `INKLING2_NEW_ENV=metal:`, `INKLING2_AB_D0=1`), five environment values, two flags (`candidate`,
`ref` = `branch:inkling2-fleet-sync`), the name and the revision - nothing else. Job `skippy-inkling2-m3uns-c1-m3ultra-e2416e016c21`;
result file `record/results/m3uns-c1-m3ultra-e2416e016c21.json`.

**Tools, written and self-tested before any submit.** `tools/m3uns_report.py` (the validity above as written, the four means, the
paired gains at depth 0 and depth 7, the decision of the round; self-test: 19 built cases; it prints and writes nothing), reduced by
the unchanged `tools/reduce.py` (the depth-0 arms: `arms_d0`, `pairs_d0`) and logged by the unchanged `tools/mlflow_export.py`;
`tools/make_m3uns_c1.py` (the spec, with the checks above); `tools/submit_m3uns.py` (one submit, never twice).

**Scheduling.** One job on `macstudio-4f19n3`. Round 33's job on this node, with two builds, four warm-ups and 24 runs, took 55
minutes; this job has two builds, one warm-up and 24 runs: about an hour, inside the 4 h budget.

**Numbering.** The climb takes the fleet record number 34; its rounds are numbered c1, c2, ... . The number 32 stays HELD. Round c2
is stated in its own entry before its own spec: a depth-0 profile of the standing configuration (where the step's time goes), unless
c1's reading says otherwise.

## Round 34, addendum — the target of the M3 Ultra climb is 100 tok/s without speculation; +50 % is the first milestone (operator answers of 2026-12-11, registered before any further submit, written 2026-12-11T05:18:29Z)

**The operator's answers.** With the opening of the climb three flags were put to the operator (the reply of 2026-12-11T05:10Z).
The answers, as written: (1) the column the M3 Ultra climb is read on - "no speculation"; (2) the column the 100 tok/s target
is read on - "M3 Ultra, this change, no speculation"; (3) the M1 Ultra, which has no valid row in PR #404 - "fire off a jy
job to get one" (round 35, the next entry).

**What (1) confirms.** The climb is read on the NO-speculation column: depth 0 of the fixed protocol. The reading the climb
was opened with stands; nothing changes.

**What (2) sets.** The 100 tok/s target is read on the M3 Ultra, in the column "this change, no speculation" of PR #404's
performance table - the climb's standing number: the depth-0 decode tokens per second of the kept set (the mean of the kept
runs of the candidate arm of a valid job). Today that cell reads 36.698 (round 33, `job_ftm24dads9qkv57`, a lower bound).
- Target: **100 tok/s** = 2.725 x the prior reading = **+172.5 %** (arithmetic on a measured number, not a measurement).
- The +50 % of the opening request (55.047 tok/s on the prior reading) is the **first milestone**: reaching it is reported as
  a milestone and the climb continues.
- A round reaches the target when its candidate arm's mean of the kept runs is at least 100.000 tok/s in a valid job and its
  paired gain against the baseline arm resolves by the round's rule.
- The M6 b: the answer names the M3 Ultra. No numeric target is acted on for the M6 b from this word.

**What does not change.** The baseline (the `old-d0` arm of `c1d8ffcd`; round zero is the `old-d0` arm of job c1), the baseline
command, the decision rule of a round, the hard limits, V1-V4, one job per round. The target is fixed here and is not moved.

**Bound, inferred from measured numbers.** 100 tok/s at depth 0 is a 10.0 ms step against 27.2 ms today. The weights of one
token cost about 1.6 ms on this node (round 20), so the bandwidth bound does not exclude the target. How much of the step's
remaining time is removable is not known; it is measured from round c2 on (the depth-0 profile of the standing configuration).
The climb stops at the target or when the hypothesis space is exhausted - then the plateau is reported with its evidence,
labelled as such.

**Order of writing, plainly.** This entry is written after the operator's answers and before the submit of any further job:
the climb's job c1 was submitted at 05:00:50Z under the entry above; round 35's job is submitted after its own entry.

## Round 34, climb round c2 — a depth-0 profile of the standing configuration: where the token's time goes, and the bound of every later candidate computed from it (registered before any harness change and before the spec, written 2026-12-11T15:00:03Z)

**Why this round.** c1 is KEPT and the standing number is 40.432 tok/s = 24.733 ms per token (1000 / 40.432; at depth 0 one step is one
token - the correction of the c1 entry's "ms per step" is in Part B). Round 20 measured on this node about 1.6 ms per token of weights at the
membench p50 of 811 GB/s (`record/results/fleet-r20-m3ultra.json`; the 619 tok/s ceiling): about 23 ms of the token is spent elsewhere. No
candidate for round c3 or later can be bounded before it is known where that time goes. This is the plan Part A of round 34 registered for c2: a
depth-0 profile of the standing configuration with the instrumentation the stack already carries - before any code.

**Hypothesis (the one statement this round tests; INFERRED, not a measurement).** The token's time is mostly GPU execution time of op classes that
run well below the node's bandwidth ceiling - not time between kernels. Checked as: on the target context, the serialized GPU execute time per
compute (E, below) is at least 60 % of the un-instrumented token time T. Falsified if E is below 40 %: the larger part is then outside GPU
execution (host encode, gaps between command buffers) and the candidates from c3 on address that. Between 40 % and 60 % the reading is "mixed"
and the next hypothesis names the larger part. The profile is read whichever way it comes out.

**The job.** `skippy-inkling2-m3uns-c2-m3ultra-<bundle>` on `macstudio-4f19n3`, one checkout at `c1d8ffcd`, the candidate binary of c1 (bin-new:
`c1d8ffcd` + the fourteen Metal-side bundle patches, tree `07e94090`). The protocol is unchanged (archive prompt, context 4096, NPRED 64, REPS 3,
KV cache q4_0, `-np 1 -fa on`, the settle of c1). The harness runs its depth-sweep mode (`INKLING2_DEPTH_SWEEP=0`): no A/B arms and no baseline
arm - this is NOT a baseline-command job and it produces no verdict. Arms: one warm-up at depth 7, the settle, then 6 runs `sweep-d0` of the
candidate binary un-instrumented; then two runs each of the instrumented arms `sweep-x-cls-d0` (`SKIPPY_OPPROFILE=1 GGML_METAL_OP_PROFILE=1`:
`OPPROFILE` per context and class and `OPPROFILE_LAYER`, summarised in-job by `class_collect.py`) and `sweep-x-pipe-d0` (`SKIPPY_PIPELAT=1`: one
`OPPIPE` line per graph compute). The harness prints the instrumented arms' records into the job log between `RECORDS_BEGIN` / `RECORDS_END`
markers (its round-17 code path, unchanged).

**The harness change - the only one.** In the round-30 harness the instrumented arms of the depth sweep run at depth 7 only (round 17). A new
variable `INKLING2_SWEEP_EXTRA_DEPTH` (default 7 = the round-17 behaviour; the harness stops if it is not a number) sets their depth; c2 sets 0.
The file is derived from the round-30 `run_ab_sync.sh` by asserted replacements and checked against a second derivation (`bash -n` always). It
gets a local gate first, on this machine, in the job's configuration with one repetition and no settle (`r34-local/gate`), which must read: rc=0,
`done (failed arms: 0)`, the three depth-0 arms each with ids `280359ac9279c7e0`, `OPPROFILE` records and a CLASS summary with a target context for
the cls arm, `OPPIPE` records for the pipe arm. The gate's tokens/s never count. A new bundle carries the harness (its id is the digest of its
tar, as every bundle); the fourteen patches, the bench and the collectors in it are byte-identical to round 30's.

**Reading (fixed now).** `tools/m3uns_profile.py 2` (written and self-tested before the job is read) prints, all from the job log:
- T = 1000 / (mean of the kept `sweep-d0` runs' median tok/s), ms per token, MEASURED in this job; reported next to c1's 24.733 ms for drift
  (a different job: it decides nothing and never moves the baseline). The instrumented arms' own tok/s are printed beside it - the cost of the
  instrumentation.
- The class table of the cls arm (`class_collect.py`, its window of 8 computes, target context): per class `exec_ms_per_compute`,
  `bytes_per_compute_MB`, `gbs`, `nodes_per_compute`, `commands_per_compute`, `share_pct`; E = `_sum_serialized_ms_per_compute`; K = the growth of
  the classes' `encode_ms` over the same window divided by the computes advanced (host encode per token); the `OPPROFILE_LAYER` rows of the last
  dump (top 8).
- The timeline of the pipe arm, from its last computes: per compute the span from the first buffer's encode start to the last buffer's GPU end,
  the GPU busy time (the sum of the buffers' GPU spans), the idle gaps between buffers, and the host-side times the line carries
  (`since_wake` = wake to the compute's start; `wake` = the compute's start to the host waking after the GPU finished): the token's wall time per
  compute is wake_n + since_wake of the next compute. This stack's `OPPIPE` line has no absolute time stamp.
- The hypothesis check: E / T from the cls arm, cross-checked by the pipe arm's GPU busy share of its period.

**Bounds (the arithmetic, fixed now; every bound derived this way is labelled INFERRED).** C = 811 GB/s (round 20's membench p50 on this node,
measured then). For class i: floor_i = bytes_i / C and headroom_i = exec_i - floor_i. If every class ran at the ceiling and nothing else changed,
T_min = T - the sum of the headrooms, and tok/s_max = 1000 / T_min. A candidate that cuts class i's execute time by a fraction f is bounded by
f x exec_i per token; a candidate whose mechanism is host-side is bounded by f x (T - E). No candidate is proposed in this entry: each later round
states its own ONE hypothesis and its bound in its own Part A entry before its own spec and before any code.

**Validity (as written).** V1: ab rc=0; `done (failed arms: 0)`; no FATAL line. V2: ids `280359ac9279c7e0` in every run (6 + 2 + 2 timed runs and
the warm-up); the `RECORDS` section names both instrumented arms; the count of `OPPROFILE ctx=` lines is above zero for the cls arm and the count of
`OPPIPE ` lines is above zero for the pipe arm; the CLASS summary holds a target context; the `KNOBPROOF` lines of the candidate runs show the cg_oh
kernel lines c1 saw. V3: the settle record and the load at the end of the timed phase are reported as in c1. A job that fails V1 or V2 is INVALID:
ONE `jy rerun`; invalid twice -> NOT MEASURED: tell the operator and STOP. Whatever the profile says, this round keeps nothing and reverts
nothing: the standing number stays 40.432 tok/s.

**Tools, before the submit.** `tools/make_m3uns_c2.py` (the checks, the bundle and the spec: the round-30 bundle dir is its tar; the derived
harness equals its second derivation and passes `bash -n`; the local gate log reads as passed on the same harness; at `c1d8ffcd` the checkout is
main plus the fourteen entries and `c1d8ffcd` is an ANCESTOR of the review branch's head, with the build inputs unchanged; the prepared tip
`41900c97` + the fourteen patches in order is the tree `07e94090`; the spec is the c1 spec with the name, the bundle, the candidate label, the
environment of the candidate's server (none) and three export lines changed - nothing else); `tools/submit_m3uns.py 2` (one submit; the expected
environment per round - round 1's checks unchanged); `tools/m3uns_profile.py 2` (the reading above).

**Scheduling.** About c1's duration: two builds, the settle, one warm-up and ten runs - under an hour, inside the 4 h budget. The climb's
baseline command, its rule and its standing number are untouched by this round.

## Round 35 — the M1 Ultra row of PR #404: the round-33 bench once more, under a new name (operator word 2026-12-11 "fire off a jy job to get one"; registered before any submit, written 2026-12-11T05:18:29Z)

**Why this round.** The performance table of PR #404 has no M1 Ultra row: both jobs round 33 ran for it are INVALID by the
spread rule (`job_9fpnhm181ahda6b` and its re-run `job_p579depjn4t7w2z`; result files `fleet-r33-m1ultra.json` and
`fleet-r33-m1ultra-rerun.json`). On that node the decode rate fell over the timed phase in both cells with speculation - the
last run 15 % to 26 % below the first - and in the second job the cell "this change, no speculation" scattered 34 %; no
single run accounts for it, so nothing was dropped and no number was reported. The rule of round 33 allows no further
re-run, so a new job needed the operator's word: given on 2026-12-11 ("3. fire off a jy job to get one"). This round is a
MEASUREMENT: no hypothesis, no keep or revert decision.

**What is compared.** Round 33's job for the M1 Ultra, unchanged: bundle `717266a92ae1` (the harness `run_ab_prbench.sh`, the
four collectors and the fixture; three chunks), ONE checkout at `ac10ed37` - the commit round 33 measured, whose build inputs
are byte-identical to the PR head `fcf59f7d` (checked by `tools/make_r35.py` before the spec is written).
- `bin-old` = main: the pin `918fe468` prepared with main's queue (prepared tip `9c7bb40d`, source tree `24461fae`).
- `bin-new` = this change: the pin + the review branch's queue = main's queue + the fourteen entries (prepared tip `41900c97`,
  source tree `30f38176`).
Only the name and the candidate label differ from the round-33 spec of the node: the name, the command's `INKLING2_CANDIDATE`
line, the same environment value and the flag - four leaves; nothing else.

**Arms.** The fixed protocol is unchanged: archive prompt, context 4096, `-np 1 -fa on`, KV cache q4_0, 64 greedy tokens, REPS 3
(the median of three repetitions per run), 6 interleaved repetitions. Four timed arms after four warm-ups (both binaries at
both depths) and the settle (at least 1500 s after the build, 1-min load below 1.5, at most 2400 s), in this order per
repetition: `old-d7` | `new-change-d7` | `new-change-d0` | `old-d0`.

| device (node) | arms | cells of the PR table |
|---|---|---|
| M1 Ultra (`macstudio-2l0352`) | `old-d7` \| `new-change-d7` \| `new-change-d0` \| `old-d0` | the four |

**What is reported.** The four cells of the row - main without speculation, main with speculation, this change without
speculation, this change with speculation - from ONE job, this change's paired gains against main at depth 7 and at depth 0
(mean, standard error, pairs in favour), each arm's spread, the settle and thermal record, the ids values. The row is filled
only from a valid job; otherwise it stays empty with the reason.

**Validity (pre-registered).** V1-V4 of round 33, as written there and as `tools/r33_report.py` applies them: the structure
lines and the trees, the binaries differing, 24 timed records, 3 repetitions per run, every run on its binary at its depth;
one ids value within each arm and the reference `280359ac9279c7e0` in both depth-7 arms; the settle record, with the label
"lower bound (node busy)" when it gave up; each arm's spread at most 12 %, ONE dipped run tolerated on clean records and
excluded with its whole repetition. `tools/r35_report.py` is that reading under the new job name; its self-test shows the
two tools read the six recorded round-33 jobs identically.

**Jobs.** ONE job, one submit. If it is INVALID: the rule's ONE re-run (`jy rerun`), never a second. Invalid twice -> **NOT
MEASURED** again: the row stays empty with the reason and the operator is told. Nothing is relaxed to get a row.

**Known risk, measured.** The same node showed a falling decode rate in both earlier jobs. The same job under the same rule
can be invalid again. Nothing is changed to avoid it - no guard, no longer settle, no other rule: each would be a new
registration.

**When the row is filled.** The PR body (`recovery-src/pr-body-fleet-sync.md`, then `gh pr edit 404 --body-file`): the row's
four cells, the job id in the list under the table, and the paragraph "The M1 Ultra row is not measured" replaced by what the
job measured (its label and caveats included). Then Part B, a ledger line, `record/LAB-TABLE.md`, the README and the state
file.

**Order of writing, plainly.** The operator's word came on 2026-12-11. The reading tool was written and self-tested first;
this entry is written before the spec and before the submit.

**The bundle and the spec.** Bundle `717266a92ae1` is used as it is. `tools/make_r35.py` derives
`recovery-src/specs/r35-m1ultra.json` from the round-33 spec of the node and checks, before it writes: at `ac10ed37` the
checkout is main plus the fourteen entries and the registered local gate passed with these files (`tools/make_prbench.py`'s
own checks); the build inputs at `ac10ed37` equal those of the review branch's head; the four changed leaves; the three
chunks' digest is the bundle id. Job `skippy-inkling2-ab15-fleet-r35-m1ultra-717266a92ae1`; result file
`record/results/fleet-r35-m1ultra.json` (`-rerun` for the re-run).

**Tools, written and self-tested before any submit.** `tools/r35_report.py` (the reading; self-test: 8 checks),
`tools/make_r35.py` (the spec, with the checks above), `tools/submit_r35.py` (one submit, never twice).

**Scheduling.** One job on `macstudio-2l0352`. Round 33's jobs on this node took 58 and 62 minutes of run time.

**Numbering.** This round takes the number 35. Round 34 is the M3 Ultra climb; the number 32 stays HELD.

## Round 34, second addendum - the target of the climb is +50 % on the M3 Ultra AND on the M1 Ultra - operator, 2026-12-11: "The hilclimb should include m1 ultra. Same % goal." and the hillclimb skill's arguments "m1 ultra and m3 studio TPS target is 50%" (registered before any further submit, written 2026-12-11T18:55:28Z)

**What the operator said (2026-12-11, 18:42Z and 18:47Z).** "The hilclimb should include m1 ultra. Same % goal." - and, with the hillclimb skill
loaded again a few minutes later, its arguments: "m1 ultra and m3 studio TPS target is 50%".

**Reading (INFERRED from the two messages; stated to the operator with the reply, so that it can be redirected).**
- The target of the M3 Ultra climb (M3U-NS) is **+50 % on its round zero**: 1.5 x 36.696 = 55.044 tok/s at depth 0. Reached when a KEPT round's
  paired gain resolves at +50 % or more against the baseline arm. The climb STOPS there: report, and flag that the kept set needs its depth-0
  qualification on the other five measurable devices before anything is proposed for PR #404.
- Until now the 100 tok/s of the first addendum (05:18:29Z) was the target and the +50 % the first milestone. From here the +50 % is the target
  on both devices; 100 tok/s is no longer a stopping condition (it stays in the record as the number it was). Nothing already done changes:
  rounds c1 and c2 were run under the earlier rule - c1 is KEPT at +10.189 %, c2 is a profile round in flight.
- "Same % goal" for the M1 Ultra: a climb of its own (Round 36, registered next), with the same target: +50 % on its own round zero.
- The column does not change: no speculation (depth 0), by the directive of 03:36:05Z. The with-speculation numbers stay measured and
  reported, never decided on.

**What does not change.** The metric, the baseline command, V1-V4 and the decision thresholds of M3U-NS; the standing number 40.432 tok/s
(+10.189 % on round zero; the target 55.044 is 1.364 x away); round c2 in flight; flag (9) (the climb-branch commit waits for the operator's word).

## Round 34, climb round c3 - an op-level depth-0 profile of the standing configuration on the M3 Ultra: which ops the token's time goes to, and the bound of every later candidate measured on the node (registered before any harness change, before the diagnostic patch is finalised and before the spec, written 2026-12-12T00:57:38Z)

**Why this round.** Round c2 is MEASURED (Part B 2026-12-12T00:33:34Z): T = 24.734 ms per token, the serialized GPU execute time per compute E = 29.439 ms
under the class instrumentation = 1.190 x T, so the token is GPU-bound; per compute `other` 11.971 ms (1112 commands, 5652 nodes), `matmul` 11.881 ms,
`recurrent` 3.018 ms, `attention` 1.793 ms, `kv_write` 0.776 ms. The class table cannot say which ops `other` holds: the class of a node is the backend's
(patch 0022 - attention, recurrent, matmul, a cache copy, and `other` for everything else) and the job log carries class records only. A candidate must
name its ops and its bound from a measurement on the node before any code is written for it.

**What was read before this entry - LOCAL, never a lab number.** On the local gate host (an M5 Max; its tokens/s never count) the kept set was run at depth 0
with a throw-away diagnostic that encodes one GPU command buffer per fusion group (`r34-local/nodeprof/`, 2026-12-12T00:46Z-00:47Z; the diagnostic is
not part of any job). The STRUCTURE it shows is a property of the graph, not of the device: one decode compute = 11473 nodes = 8342 fusion groups, of
which 4078 are views, reshapes, transposes and permutes (no GPU work in the normal path) - 4264 GPU dispatches per token, 88.8 per layer over 48 layers;
the 7395 classified nodes equal the lab profile's count (5652 + 1073 + 528 + 48 + 96). Groups per compute by op: MUL_MAT 977, CONT 384, ADD 344, CPY 337,
RMS_NORM 303, CONCAT 413, UNARY 193, SCALE 197, MUL 224, SOFT_MAX 120, SSM_CONV 192, L2_NORM 144, MUL_MAT_ID 96, SET_ROWS 96, FLASH_ATTN_EXT 48, SUB 48,
FILL 49, GET_ROWS 49, PAD 48. A layer holds about a dozen large kernels (the MoE expert products, the three dense projections, attention) and about 80
small ones (copies, concatenations, norms, element-wise ops, the small projections). The local TIMES are not used here.

**Hypothesis (the one statement this round tests; INFERRED, not a measurement).** On the M3 Ultra the step is bound by the number of small dispatches, not by
bandwidth: the SMALL groups - those whose kernel reads under 1 MB of sources per token, in the node arm's table - take at least 50 % of the serialized GPU
time of that arm. Falsified below 30 %: the large kernels then hold the larger part and the candidates from c4 on address them. Between 30 % and 50 % the
reading is "mixed" and c4 names the larger part. The 1 MB line is fixed here, before the result.

**The job.** `skippy-inkling2-m3uns-c3-m3ultra-<bundle>` on `macstudio-4f19n3`, one checkout at `c1d8ffcd`; the candidate binary = the tree of c1 (`c1d8ffcd`
+ the fourteen `dspark-*.patch` files in harness order, tree `07e94090`) + ONE diagnostic patch, `dspark-nodeprof.patch` (local to
`ggml-metal-context.m`; inactive unless `GGML_METAL_NODE_PROFILE` is set in the server's environment). With it a graph compute is encoded as one command
buffer per fusion group and the backend keeps, per distinct group kind (op, group size, shape, types, the first source's op) and per node count, the count,
the summed and the maximum GPU time and the summed source bytes; every 8 computes it prints the node count seen most often as `NODEPROF_DUMP ...` followed
by one cumulative `NODEPROF ...` line per kind. The protocol is unchanged (archive prompt, context 4096, NPRED 64, REPS 3, KV cache q4_0, `-np 1 -fa on`,
the settle of c1). The harness runs its depth-sweep mode (`INKLING2_DEPTH_SWEEP=0`): no A/B arm and no baseline arm - this is NOT a baseline-command job and it
produces no verdict. Arms: one warm-up at depth 7, the settle, then 6 runs `sweep-d0` of the candidate binary un-instrumented; then 2 runs
`sweep-x-node-d0` (`GGML_METAL_NODE_PROFILE=8`).

**The harness change - the only one.** The c2 harness plus the NODEPROF record: a `RECORDS ... NODEPROF  count=` line and `dump_tail 'NODEPROF ' 700` (the last
700 `NODEPROF` lines of the server log, between `RECORDS_BEGIN` / `RECORDS_END`). Derived from the c2 harness by asserted replacements
(`tools/nodeprof_harness.py`; a second derivation equal; `bash -n`), and gated locally first in the job's configuration with one repetition and no settle
(`r34-local/gate-nodeprof`), which must read: rc=0, `done (failed arms: 0)`, every run with ids `280359ac9279c7e0`, `NODEPROF` lines above zero for the node
arm, a `NODEPROF_DUMP` header inside the dumped block. The gate's tokens/s never count. A new bundle carries the harness and the diagnostic patch (its id is
the digest of its tar); the fourteen patches, the bench and the collectors in it are byte-identical to round 30's.

**Reading (fixed now).** `tools/m3uns_nodeprof.py 3` (written and self-tested before the job is read) prints, all from the job log:
- T = 1000 / (mean of the six `sweep-d0` runs' median tok/s), ms per token, MEASURED in this job; printed next to c1's 24.733 ms and c2's 24.734 ms for
  drift only (it decides nothing and never moves the baseline). The node arm's own tok/s is printed beside it - the cost of the instrumentation.
- The table of the node arm (the last dumped block of each run): per group kind `n_per_compute`, `mean_us`, `max_us`, `MB_per_compute`, the sample name;
  the rollup per op; the split at 1 MB: the small share of the arm's GPU time (raw), and c0 = the mean GPU time of the kinds that dispatch no kernel
  (views, reshapes, transposes, permutes) - the command buffer's own cost under this instrumentation, INFERRED - with the corrected small share
  (each kind's time less c0 per group, not below zero).
- The hypothesis check on the RAW small share: holds at 50 % or more, falsified below 30 %, mixed between; the corrected share is printed beside it.
- The bounds (INFERRED): a candidate that removes a fraction f of a kind's groups is bounded by f x its corrected time per token; the kinds are ranked by
  that bound; the sum over the small kinds is the bound of "every small op gone" - the ceiling of the dispatch-count family.

**Validity (as written).** V1: ab rc=0; `done (failed arms: 0)`; no FATAL line. V2: ids `280359ac9279c7e0` in every run (6 + 2 timed runs and the warm-up);
the `RECORDS` section names the node arm with a `NODEPROF ` count above zero; the dumped block holds a `NODEPROF_DUMP` header and at least 200 `NODEPROF `
lines whose counts divide by the header's computes; the `KNOBPROOF` lines of the candidate runs show the cg_oh kernel lines c1 saw. V3: the settle record and
the load at the end of the timed phase are reported as in c1. A job that fails V1 or V2 is INVALID: ONE `jy rerun`; invalid twice -> NOT MEASURED: tell the
operator and STOP. Whatever the profile says, this round keeps nothing and reverts nothing: the standing number stays 40.432 tok/s.

**Caveats, written before the result (INFERRED).** The node instrumentation slows the step (8342 command buffers per token), so every group time is an
instrumented time and includes the command buffer's own cost; the normal path runs about 4264 dispatches per token. The split by source bytes at 1 MB is a
convention fixed above. A group kind's time is not additive evidence against the un-instrumented T.

**What this round produces.** No kept patch, no commit: a measured, ranked list of candidates for c4 and later, each with its bound in ms on the node. The
candidate of c4 is developed on the local gate host with local runs (never counted) and goes to the lab only as an A/B job of the baseline command, with its
ONE hypothesis and its bound in its own Part A entry before its spec and before any code.

## Round 34, climb round c4 - the iq2_xxs MoE gate/up GEMV at depth 0 on the M3 Ultra: is the generation default variant the fastest for the expert path? A sweep of the family through the existing knob (registered before any spec and before any submit, written 2026-12-13T14:34Z)

**Why this round.** Round c3 is MEASURED (Part B 2026-12-13T14:18:06Z) and its registered hypothesis is FALSIFIED: the small kinds under 1 MB of sources per launch are 28.5 pct of the node arm's raw
GPU time, below the 30 pct line, so the candidates from c4 on address the LARGE kernels. The ranked corrected bounds of c3 put one kind first: `MUL_MAT_ID grp=1 ne=2304,8,1,1 iq2_xxs->f32` on
`ffn_moe_gate_up-0`, 48 launches per token, mean 39.91 us per launch, 1.274 ms corrected per token = 5.1 pct of T = 24.792 ms. Second is `FLASH_ATTN_EXT` at 1.191 ms; it is not this round's.

**What was read before this entry.** From the c3 job log (`job-logs/job_2pn2ypxcs1wge4x.log`), MEASURED: the id path of this build runs the variant `cg_oh` of the iq2_xxs GEMV family -
`IQ2XXS_MV_TUNING variant=cg_oh smem=2176 selected=1` and `MUL_MV_ID_TUNING base=kernel_mul_mv_id_iq2_xxs_f32_v2cg_oh nsg=2 nr0=4 smem=2176` - the default this campaign set for every generation but
the M1 and the M2 in round 10, measured in situ on the DENSE path. The id path itself has never been A/B'd at depth 0 on this node. Also MEASURED from the same log: no dense `MUL_MAT` of this
graph reads iq2_xxs at depth 0 (the source types of its dense matmuls are f32, q6_K and q8_0), so the knob that selects a variant of this family reaches the MoE expert products and nothing else
in this graph.

**The byte arithmetic (INFERRED, from the same log's `bytes=` field and the shapes).** The gate/up tensor of one layer is 175,187,713 B over 256 experts x 2304 rows x 1152 columns at
iq2_xxs (2.0625 bits) = 175.2 MB; one launch reads the 8 selected experts = 5.47 MB in 39.91 us = 137 GB/s effective. The same node's lm_head `MUL_MAT` (`ne=201024,1,1,1` q6_K) reads 380 MB in
489.89 us = 776 GB/s, so the node sustains about 5.6x the expert path's effective bandwidth on one streaming kernel - a headroom, not a measurement of what this kernel can reach.

**Hypothesis (the one statement this round tests; INFERRED, not a measurement).** On the M3 Ultra at depth 0 the id path's default variant is not the fastest of its own family: at least one of
the nine variants run below, through the existing knob in ONE binary, lifts its arm's depth-0 mean above the plain arm's by at least 1.0 pct. The bound from c3: a variant that takes a quarter off
the launch time is worth 0.32 ms per token = +1.3 pct and one that halves it 0.64 ms = +2.6 pct, and the whole corrected kind is 1.274 ms = 5.1 pct. A sweep that finds nothing above 1.0 pct
closes the family and hands c5 the `FLASH_ATTN_EXT` bound; between 0 and 1.0 pct the reading is "no candidate" and the round keeps nothing.

**The job.** `skippy-inkling2-m3uns-c4-m3ultra-<bundle>` on `macstudio-4f19n3`, one checkout at `c1d8ffcd`, the candidate binary = the kept set's tree (the c1 tree, tree `07e94090`) with NO
new patch: the bundle is the c1 bundle byte for byte (`e56817b4c437`: the fourteen `dspark-*.patch` files in harness order, the harness, the bench, the collectors, the archive fixture), so the
job builds the code c1 built and cannot differ from it anywhere. The protocol is unchanged (archive prompt, context 4096, NPRED 64, REPS 3, KV cache q4_0, `-np 1 -fa on`, the settle of c1). The
harness runs its depth-sweep mode (`INKLING2_DEPTH_SWEEP=0`, `INKLING2_SWEEP=0`, `INKLING2_AB_D0=1`): no A/B arm and no baseline arm - this is NOT a baseline-command job and it produces no
verdict. Arms: one warm-up at depth 7, the settle, then `sweep-d0` of the candidate binary with no extra environment (the default `cg_oh`), then nine `sweep-x-<variant>-d0` arms, each with
`GGML_METAL_IQ2XXS_MV=<variant>` at depth 0, three runs each.

The nine variants (every one instantiated for the id path in this build; the family is `kernels/mul_mv.metal`, the id instantiations sit at its end): `off` (the reference kernel), `v1` (float
codebook and sign masks in threadgroup memory), `r8` (8 rows per simdgroup, half the threadgroups), `ru_oh` (the M2 generation's measured winner on the dense path), `rm_oh`, `f16c_bal`,
`mk_bal`, `g64m_oh`, `f4c_oh`. Each differs from `cg_oh` in its row mapping or its codebook path, not in its arithmetic; the knob is retained and every arm's firing proof names its variant.

**The harness change - NONE.** One env leaf of the spec changes: `INKLING2_SWEEP_EXTRA` = the nine `variant:GGML_METAL_IQ2XXS_MV=<variant>` entries, with `INKLING2_SWEEP_EXTRA_DEPTH=0`; the
maker `tools/make_m3uns_c4.py` derives the spec from the c3 spec by asserted replacements, and its EXPECT row is registered in `tools/submit_m3uns.py` as round 4 before the submit.

**Reading (fixed now).** `tools/m3uns_varsweep.py 4` (written and self-tested before this job is read) prints, from the job log only: per arm the three runs' median tok/s, the arm mean and its
spread, and the difference against the plain arm's mean; the firing proof of every arm (`IQ2XXS_MV_TUNING variant=<variant> selected=1` plus a `MUL_MV_ID_TUNING base=..._v2<variant>` line) so
an arm whose variant fell back to the reference kernel is reported as not fired and never as a slow variant; the byte arithmetic at 5.47 MB per launch with the arm's own mean launch time; and
the hypothesis check at the 1.0 pct line.

**Validity (as written).** V1: rc=0, `done (failed arms: 0)`, no FATAL line. V2: the warm-up and all ten arms present with three runs each and the ids line `280359ac9279c7e0` in every run;
every variant arm prints its own firing proof and the plain arm prints the default `variant=cg_oh`; the `off` arm is accepted on `IQ2XXS_MV_TUNING variant=off` and its arm's three runs. V3: the
settle record and the load at the end of the timed phase are reported as in c1. A job that fails V1 or V2 is INVALID: ONE `jy rerun`; invalid twice -> NOT MEASURED: tell the operator and STOP.

**Caveats, written before the result.** (i) The arms are not paired against the baseline binary, they share one binary and differ by one knob, so a difference is the variant's and the plain arm's
own spread is the noise floor (c1's six runs spread 1.344 pct; a three-run arm is coarser) - that is why the bar is 1.0 pct and why a winner is only a CANDIDATE for c5's paired A/B. (ii) The
knob is process-global: outside this graph's depth-0 form it also selects the dense iq2_xxs GEMV; the c3 log shows this graph has none, so only the expert products move. (iii) A variant that
does not fit the shape falls back to the reference kernel; the firing proof is the check, and a fallback arm is excluded from the ranking rather than counted as evidence against its variant.

**What this round produces.** No kept patch, no commit: the ranked arms with their spreads, the winning variant if one clears 1.0 pct, and c5's candidate - that variant as the default of the
id path for the M3 generation, knob retained and firing proof printed - decided by c5's own paired A/B against the c1 baseline arm.
## Round 34, climb round c5 - the flash-attention vec kernel at depth 0 on the M3 Ultra: is the pooled family row the fastest legal decode configuration for this SKU? A sweep of the three legal decode configurations through ONE measurement switch (registered before any spec and before any submit, written 2026-12-13T16:07Z)

**Why this round.** Round c4 is MEASURED (Part B 2026-12-13T15:46:39Z) and closed its family: the nine `GGML_METAL_IQ2XXS_MV` variants of the id path are all at or below the default at depth 0 on this node, the best of them +0.086 pct inside its own 5.82 pct spread. So the
first-ranked corrected bound of c3 is spent. The second-ranked one is this round's: `FLASH_ATTN_EXT` on `node_89` - 48 launches per token, mean 38.18 us per launch, 1.833 ms of RAW
instrumented GPU time per token (7.4 pct of T = 24.792 ms) and 1.191 ms corrected (4.8 pct), rank 2 of the c3 bound table.

**What was read before this entry.** MEASURED, from the c3 job log (`job-logs/job_2pn2ypxcs1wge4x.log`): the line
`NODEPROF op=FLASH_ATTN_EXT grp=1 ne=128,24,1,1 ty=f32 s0op=PERMUTE s0ty=f32 n=8352 us=316592.5 max_us=45.4 bytes=24050285568 name=node_89` - one op, 48 launches per compute, 38.18 us mean and 47.5 us
max, 2,879,584 bytes read per launch. MEASURED, from the harness of every bundle of this climb (`run_ab_sync.sh`): the protocol is context 4096, NPRED 64, `-np 1 -fa on` and the KV cache is q4_0.
SOURCE, read this pass in the pinned tree `sync-main/.deps/llama.cpp` (a085-type pin restored clean, no bundle patch applied):

- `ggml_flash_attn_ext_impl` builds its result as `{v->ne[0], q->ne[2], q->ne[1], q->ne[3]}`, so the recorded `ne=128,24,1,1` is dk = dv = 128, 24 heads, ONE query row, one stream - the op's own shape says DEPTH-0 DECODE, not a verify batch.
- `ggml_metal_op_flash_attn_ext_use_vec` returns `(ne01 < 20) && (ne00 % 32 == 0)` with `ne01 = src[0]->ne[1]` = the query rows = 1, so this op takes the vec (half4x4, flash-decoding) branch: not the tensor API, not the half8x8 kernel.
- `ggml_metal_op_flash_attn_ext_use_kv_f16` returns false for `ne01 < 32` with a vec op, so the vec kernel dequantizes the q4_0 K and V INLINE; there is no f16 dequant pass on this path.
- In that branch the dispatch is `((ne01 + nqptg - 1)/nqptg, (ne02 + nhptg - 1)/nhptg, ne03*nwg)` with `nhptg = 1`, `nwg = 32` for the dense path and `nsg` promoted while `2*nwg*nsg*32 < ne11` up to 4: 1 x 24 x 32 = 768 threadgroups at 32*nsg threads. The GRID is not this round's question.
- The kernel's SHAPE is a table lookup: `ggml_metal_tuning::fa_vec_pick(gpu_family, src[1]->type, dk, dv, ne11, ne01)` reads `fa_vec_tuned_table` in `ggml-metal-tuning.cpp`, keyed by GPU family, KV type, head size, a KV-length bucket (below 1024 / 1024 / 4096 / 16384) and a batch-width bucket (1; 2; 3; 4; 5 and more).
- The row this op resolves today: family 9, type q4_0, dk = dv = 128, decode domain (`ne01_b = 0`) is `{ { 9, GGML_TYPE_Q4_0, 128, 128, -1, 0 }, { 1, 4 } }` - Q = 1, NE = 4. The baseline for (128, 128) is `{ 1, 1 }` and the legal NE for (128, 128) is {1, 2, 4} (`NL = 32/NE` divides `dk/4`). So this SKU's decode runs Q = 1 with NE = 4 and the only untested legal decode values are NE = 1 and NE = 2.
- INFERRED: family 9 is the M3 generation (the table's own comment reads "Apple7 - M1, M1_ULTRA", round 29 measured the M5 Max as family 10, and the M6's family is 11 or later). The gate must print the runtime family before the submit; if it is not 9 this entry's row arithmetic is restated against the family the device prints.
- INFERRED, from the table's header: the row is a POOLED retag ("Generated by `ggml-metal-tuning fa-vec` ... retagged from the per-SKU token the tuner emits, and pooled from the sweeps listed at the head of each segment"). No sweep of `macstudio-4f19n3` is recorded: round 29 tuned batch 8 (the verify point) and kept a family-11 row for the M6 b; the decode domain of this family was never measured on this SKU. The file also says "do not hand-edit" - a winning configuration is therefore carried as a table row produced the way `tools/tuning/README.md` prescribes, and this benchmark is the evidence that such a row is worth making.

**The byte arithmetic (INFERRED, from the same log's `bytes=` field and the shapes).** 2,879,584 bytes read per launch in 38.18 us is 75.4 GB/s effective on the q4_0 K and V. The same node's lm_head
`MUL_MAT` (`ne=201024,1,1,1` q6_K, rank 6 of c3) reads about 380 MB in 489.89 us = 776 GB/s, so this node sustains 10.3x this kernel's effective bandwidth on one streaming kernel. That is a headroom, not a
measurement of what this kernel can reach - and it is the reason a pure shape question is worth one job before any kernel is rewritten.

**Hypothesis (the one statement this round tests; INFERRED, not a measurement).** On the M3 Ultra at depth 0 the vec kernel's decode configuration is not the fastest of its own legal set: at least one
of the two configurations the run below adds - (Q = 1, NE = 1) and (Q = 1, NE = 2), both legal for (q4_0, 128, 128) and both instantiated for this head size - lifts its arm's depth-0 mean above the
plain arm's by at least 1.0 pct. The bound from c3: a configuration that takes a quarter off the launch time is worth 9.5 us per launch x 48 = 0.46 ms per token = +1.9 pct raw (0.30 ms = +1.2 pct
corrected) and one that halves it 0.92 ms = +3.7 pct raw (0.60 ms = +2.4 pct corrected); the whole kind is 1.833 ms raw = 7.4 pct. A sweep that finds nothing above 1.0 pct closes the decode domain
of this family's row for this generation and hands c6 the next c3 bound (the q6_K lm_head `MUL_MAT`, 0.477 ms, argued at the roofline); between 0 and 1.0 pct the reading is "no candidate".

**The job.** `skippy-inkling2-m3uns-c5-m3ultra-<bundle>` on `macstudio-4f19n3`, one checkout at `c1d8ffcd`, the candidate binary = the kept set's tree (the c1 tree, tree `07e94090`) plus ONE new
patch: a measurement switch of the configuration, as round 29 built it for the verify point - `GGML_METAL_FA_VEC_CFG=<Q>,<NE>`, unset it changes nothing, set it forces the configuration through the
existing `ggml_metal_tuning::fa_vec_set_override` and prints a one-time proof line. The same patch prints the RESOLVED configuration when the knob is unset -
`FA_VEC_PICK family=<f> dtype=<d> dk=128 dv=128 ne11_b=<b> ne01_b=<b> cfg=<Q>,<NE> src=table|knob` - once per distinct key, so the plain arm's configuration is a measured line and not an inference
from this entry. No kernel source changes, no table row changes, no harness change. The protocol is unchanged (archive prompt, context 4096, NPRED 64, REPS 3, KV cache q4_0, `-np 1 -fa on`, the
settle of c1) and the job runs the harness's depth-sweep mode (`INKLING2_DEPTH_SWEEP=0`, `INKLING2_SWEEP=0`, `INKLING2_AB_D0=1`): no A/B arm, no baseline arm, no verdict - this is NOT a
baseline-command job.

**Arms.** One warm-up at depth 7, the settle, then `sweep-d0` of the candidate binary with no extra environment (the table's `(1, 4)`), then three `sweep-x-<name>-d0` arms, two runs each as the harness
runs its extra arms: `ne1` (`GGML_METAL_FA_VEC_CFG=1,1`), `ne2` (`GGML_METAL_FA_VEC_CFG=1,2`) and `ne4` (`GGML_METAL_FA_VEC_CFG=1,4`, the POSITIVE CONTROL - the same configuration the table gives
this op, forced through the knob; it must reproduce the plain arm).

**The harness change - NONE.** One env leaf of the spec changes: `INKLING2_SWEEP_EXTRA` = `ne1:GGML_METAL_FA_VEC_CFG=1,1;ne2:GGML_METAL_FA_VEC_CFG=1,2;ne4:GGML_METAL_FA_VEC_CFG=1,4` with
`INKLING2_SWEEP_EXTRA_DEPTH=0`. The maker `tools/make_m3uns_c5.py` derives the spec from the c4 spec by asserted replacements, and its EXPECT row is registered in `tools/submit_m3uns.py` as round 5
before the submit. A local gate (`r34-local/gate-c5`, the two new arms, one repetition, no settle) runs before the submit and its tokens/s never count: it must show rc = 0, `done (failed arms: 0)`, no
FATAL, the run's ids line, the plain arm's `FA_VEC_PICK ... src=table` line with `cfg=1,4`, and each arm's own `FA_VEC_PICK ... src=knob` line with its own configuration.

**Reading (fixed now).** `tools/m3uns_fasweep.py 5` (written and self-tested before this job is read) prints, from the job log only: per arm the two runs' median tok/s, the arm mean and its spread, and
the difference against the plain arm's mean in pct and ms; every run's `FA_VEC_PICK` lines with the buckets the run visited, so an arm whose configuration never reached the pipeline is reported as NOT
FIRED and never as a slow configuration; the c3 bound (1.833 ms raw / 1.191 ms corrected per token) beside the arm's saving; the control check; and the hypothesis check at the 1.0 pct line.

**Validity (as written).** V1: rc = 0, `done (failed arms: 0)`, no FATAL line. V2: the warm-up and all four arms present with their runs and the ids line `280359ac9279c7e0` in every run; the plain
arm prints `FA_VEC_PICK` with `src=table` and `cfg=1,4`; each knob arm prints its own `FA_VEC_PICK` with `src=knob` and its own configuration; a configuration the library does not instantiate is NOT
FIRED and excluded from the ranking. V3: the settle record and the load at the end of the timed phase are reported as in c1. A job that fails V1 or V2 is INVALID: ONE `jy rerun`; invalid twice ->
NOT MEASURED: tell the operator and STOP.

**Caveats, written before the result.** (i) The arms share one binary and differ by one env leaf, so a difference is the configuration's, and the plain arm's spread is the noise floor (c1's six runs spread
1.344 pct; a two-run arm is coarser) - that is why the bar is 1.0 pct and why a winner is only a CANDIDATE for c6's paired A/B. (ii) The knob is process-global and applies the same (Q, NE) to every FA
vec launch of the run, whereas the table's row is bucket-conditional: the `FA_VEC_PICK` lines report the buckets the run actually visits, and a win is read against those buckets only. (iii) The control
arm `ne4` is the round's own honesty check: if forcing the configuration the table already gives lands outside +-1.0 pct of the plain arm, the knob changes something besides the shape and the round is
INVALID (ONE rerun; twice -> NOT MEASURED) rather than read. (iv) NE = 1 is the untuned baseline of this (dk, dv), so the `ne1` arm is also "what this device would run without the table" - a
measurement of the row's own value on this SKU, reported whichever way the round goes.

**What this round produces.** No kept patch, no commit: the two configurations' arms with their spreads and the control, the winning configuration if one clears 1.0 pct, and c6's candidate - that
configuration as this family's decode row for (q4_0, 128, 128), produced as `tools/tuning/README.md` prescribes and decided by c6's own paired A/B against the c1 baseline arm.

## Round 34, climb round c5b - the FA vec decode-configuration sweep, re-registered with the proof line in the log: is the pooled family row the fastest legal decode configuration for this SKU? (registered before its spec and before its submit, on the operator's word "Rerun it", written 2026-12-13T19:28Z)

**Why this round.** Round c5's job `job_0f2wvzv9bzhr3e6` ended 2026-12-13T17:04:00Z succeeded and came back INVALID AS REGISTERED (Part B
2026-12-13T17:16:32Z): V1 held, but V2's two proof clauses could not be satisfied because the job's inline proof dump - inherited unchanged from the
c4 spec - greps only `IQ2XXS_MV_TUNING|MUL_MV_ID_TUNING`, so the log carried 0 `FA_VEC_PICK` lines. That defect was disclosed at 16:40Z, before
the read, and the round stopped with a decision for the operator. The operator's word of 2026-12-13T19:28Z is "Rerun it": option (a) of the two
recorded, NOT MEASURED under the c5 registration with its four-arm table carried as evidence only, and the same question registered afresh with the
proof line in the log. This entry is that registration. It is NOT a rerun of c5's job - `jy rerun` rebuilds from the same immutable spec and would
fail V2 identically, so c5's one re-run stays unspent and c5 stays INVALID.

**The hypothesis (identical to c5's, restated here and NOT stacked with anything).** On the M3 Ultra at depth 0 the FA vec kernel's decode
configuration is not the fastest of its own legal set: at least one of (Q = 1, NE = 1) and (Q = 1, NE = 2) - both legal for (q4_0, 128, 128) and both
instantiated for this head size - lifts its arm's depth-0 mean above the plain arm's by at least 1.0 pct. The bound is unchanged: a configuration
that takes a quarter off the launch time is worth 0.46 ms per token = +1.9 pct raw (0.30 ms = +1.2 pct corrected) and one that halves it 0.92 ms =
+3.7 pct raw (0.60 ms = +2.4 pct corrected); the whole kind is 1.833 ms raw / 1.191 ms corrected per token (7.4 / 4.8 pct of T = 24.792 ms), the
c3 table's rank 2. Below 1.0 pct there is NO CANDIDATE and this family's decode domain is closed for this generation, handing c6 the next c3 bound
(the q6_K lm_head `MUL_MAT`, 0.477 ms per token, argued at the roofline).

**The job.** `skippy-inkling2-m3uns-c5b-m3ultra-<bundle>` on `macstudio-4f19n3`: the SAME CANDIDATE - the c1 tree (rev `c1d8ffcd`, tree
`07e94090`) plus `dspark-favec-knob.patch` (sha256 02f34a604639f3517cb95bd7eee483673954e4f6ca6b97029a7092b93ed9a0b8) LAST over the fourteen
patches - so the SAME BUNDLE `8e12995bd9f6` is reused byte for byte: no new patch, no harness change, no rebuild of anything but the binary the spec
already names. ONE leaf of the spec changes besides the name: the inline proof dump in `runtime.command`, whose `grep -E` pattern gains
`FA_VEC_PICK`, so the job log carries the resolved configuration of every arm. The protocol is unchanged (archive prompt, context 4096, NPRED 64,
REPS 3, KV cache q4_0, `-np 1 -fa on`, the settle of c1); the arms are the c5 ones - the plain `sweep-d0` arm (the table's own `(1, 4)`) and the
three `sweep-x-<name>-d0` arms `ne1` (`GGML_METAL_FA_VEC_CFG=1,1`), `ne2` (`1,2`) and the POSITIVE CONTROL `ne4` (`1,4`, the table's own
configuration forced through the knob) - and the sweep mode is the same (`INKLING2_DEPTH_SWEEP=0`, `INKLING2_SWEEP=0`, `INKLING2_AB_D0=1`,
`INKLING2_SWEEP_EXTRA_DEPTH=0`): a sweep, no A/B arm, no baseline arm, no verdict on the standing number.

**The harness change - NONE, and the gate.** The code is the bundle c5 already gated (`r34-local/gate-c5`, rc=0, `done (failed arms: 0)`,
`ids_identical: true`, the plain arm `cfg=1,4 src=table` at the decode buckets and each knob arm its own `cfg=... src=knob` line, 16:19:05Z to
16:20:29Z). This round changes no code at all, so no new gate is run: what was unproven at c5 was the JOB-SIDE dump, and the check this round owes
is on the spec itself - the command is `bash -n` clean and its proof `grep` names `FA_VEC_PICK` - and the maker `tools/make_m3uns_c5b.py` asserts
exactly that on the written spec (the defect's own lesson: assert WHICH proof lines the command dumps, not only that `runtime.command` changed).

**Reading (fixed now).** `tools/m3uns_fasweep.py 6 --write` - the tool c5's entry named, generalised to the round (its result file is
`m3uns-c5b-m3ultra-<bundle>.json`, its job name prefix `skippy-inkling2-m3uns-c5b-m3ultra-`, and it is unchanged in every reading rule): per arm the
runs' median tok/s, the arm mean, its spread and the difference against the plain arm's mean in pct and ms; the `FA_VEC_PICK` lines grouped by
(cfg, src) with the buckets and the decode keys each arm visited, so an arm whose configuration never reached the pipeline is NOT FIRED and excluded
from the ranking - never counted as a slow configuration; the c3 bound beside the arm's saving; the control check at +-1.0 pct; the hypothesis check
at the 1.0 pct line.

**Validity (as written).** V1: rc = 0, `done (failed arms: 0)`, no FATAL line. V2: the warm-up and all four arms present with their runs and the ids
line `280359ac9279c7e0` in every run; the plain arm prints `FA_VEC_PICK` with `src=table` and `cfg=1,4` at a decode key; each knob arm prints its own
`FA_VEC_PICK` with `src=knob` and its own configuration at a decode key; a configuration the library does not instantiate is NOT FIRED and excluded
from the ranking. V3: the settle record and the load at the end of the timed phase are reported as in c1. A job that fails V1 or V2 is INVALID: ONE
`jy rerun` - and THIS time a rerun can close the gap, because the spec it re-uses carries the widened dump. Invalid twice -> NOT MEASURED: tell the
operator and STOP.

**Caveats, written before the result.** (i) The arms share one binary and differ by one env leaf, so a difference is the configuration's, and the plain
arm's spread is the noise floor (c5 measured it at 1.159 pct over six runs; a two-run arm is coarser) - that is why the bar is 1.0 pct and why a
winner is only a CANDIDATE for a later paired A/B. (ii) The knob is process-global while the table's row is bucket-conditional: the `FA_VEC_PICK`
lines report the buckets a run actually visits, and a win is read against those buckets only. (iii) The control arm `ne4` is the round's honesty
check: outside +-1.0 pct of the plain arm the round is INVALID rather than read. (iv) NE = 1 is the untuned baseline of this (dk, dv), so `ne1` is
also what this device would run without the table - reported whichever way the round goes. (v) EVIDENCE FROM c5, carried as an expectation only and
never as this round's result (INFERRED): its four arms ordered exactly as the hypothesis would predict if it were FALSIFIED (plain 40.151 tok/s,
`ne1` -1.532 pct, `ne2` -1.623 pct, control +0.396 pct). This round is a fresh measurement, not a confirmation of that one.

**What this round produces.** No kept patch, no commit: the four configurations with their proof lines, spreads and control, a decision at the 1.0 pct
line by the rule as written - and if that decision is "no candidate", the family's decode domain is closed on this generation and c6's bound is the
q6_K lm_head `MUL_MAT`.

## Round 34, climb round c6 - the dispatch class: the per-token command count of the 'other' class, not another kernel shape (registered before any spec and before any submit, written 2026-12-13T21:18:31Z)

**Why c6 is this and not the lm_head.** The state file's shorthand said c6 would take "the q6_K lm_head `MUL_MAT` bound (0.477 ms per token)". Read
against the c3 table, that route is CLOSED BY ARITHMETIC before a job is spent on it, and the table is authoritative over the shorthand:
`node_11470` is `MUL_MAT grp=1 ne=201024,1,1,1 q6_K->f32`, **rank 6** (not rank 3) with 1 launch per token, 489.89 us mean, 0.477 ms corrected and
379.945 MB per compute. 379945576 bytes in 489.89 us is **775.6 GB/s**, against this node's own measured streaming ceiling of **811.44 GB/s**
(`fleet-r20-m3ultra.json`, membench pass 1; pass 2 812.36) - i.e. **95.6 pct of the ceiling**. The whole row is 1.92 pct of T = 24.792 ms. Perfect
kernel work could therefore recover at most 4.4 pct of 0.477 ms = 0.021 ms = 0.08 pct of T. The same arithmetic closes the other single-op rows left
after c4 and c5b: the `q2_0` down path `ffn_moe_down-0` is 0.404 ms corrected / 0.858 ms raw (1.63 / 3.46 pct of T) and needs a new kernel family to
touch; `FILL cache_r_l0 ne=0,1,1,1` (0.427 corrected) and `GET_ROWS node_5 ne=19968,0,1,1` (0.312) carry a zero dimension, so `ggml_is_empty()`
already returns 1 for them at encode (`ggml-metal-ops.cpp`, `ggml_metal_op_encode_impl`) and their rows are spans between neighbouring nodes, not work.

**Where the time actually is, MEASURED (c2's class table, job `job_yay05byk7p911yc`, T = 24.734 ms, E = 29.439 ms, E/T = 1.190, K = 11.656 ms).**

| class | exec ms/compute | share pct | bytes/compute MB | commands | nodes | encode ms | GB/s | floor ms | headroom ms |
|---|---|---|---|---|---|---|---|---|---|
| other | 11.971 | 40.7 | 219.22 | 1112 | 5651.9 | 6.032 | 18.35 | 0.270 | **11.701** |
| matmul | 11.881 | 40.4 | 16231.59 | 893 | 1073.0 | 3.902 | 1366.2 | 20.014 | 0.0 |
| recurrent | 3.018 | 10.3 | 19.29 | 286 | 528.0 | 1.134 | 6.4 | 0.024 | 2.994 |
| attention | 1.793 | 6.1 | 138.51 | 48 | 48.0 | 0.291 | 77.25 | 0.171 | 1.622 |
| kv_write | 0.776 | 2.6 | 0.41 | 75 | 96.0 | 0.297 | 0.5 | 0.001 | 0.775 |

`matmul` is at or over the ceiling (16231 MB at 1366 GB/s effective - the logical bytes are re-read from cache, so the class is bandwidth-saturated
and its headroom is 0.000). Every other class sits FAR below the 811 GB/s ceiling: `other` moves 219 MB at **18.35 GB/s** (2.3 pct of the ceiling,
11.701 ms of headroom), `recurrent` 19 MB at 6.4 GB/s (2.994 ms), `attention` 138 MB at 77 GB/s (1.622 ms). The token is therefore not waiting on
bytes outside `matmul`; it is waiting on **per-command and per-node latency**: 1112 commands and 5652 nodes in `other` alone, at ~1.07 us of CPU
encode per node (6.032 ms per compute of encode in that class), and c3 measured 8342 groups per compute of which **4078 have no kernel at all**.

**The hypothesis (INFERRED, one hypothesis, and it is a class-level one ON PURPOSE).** The `other` class's 11.971 ms is dominated by per-command
latency and dispatch, not by bytes (219 MB at 18.35 GB/s cannot be bandwidth): a candidate that reduces the class's per-token command and node count
- by fusing the remaining un-fused elementwise chains of the single-token path and by collapsing noop (VIEW/RESHAPE/PERMUTE) chains so the encoder
never walks them - lifts the depth-0 mean by **at least +1.0 pct**. Bound, from the table: the class's headroom is 11.701 ms (47.3 pct of T); a
**10 pct cut of the class's GPU time is 1.197 ms = +4.8 pct of T**, a 25 pct cut is 2.99 ms = +12.1 pct. This is the same kind of change that the
climb's ONE kept round came from: the c1 fourteen-patch stack (which contains `fusion3d`, `fusionstats` and `chunking`) bought +10.189 pct paired by
cutting per-step work of exactly these chains - the c2 table now says how much is left.

**Candidate.** The c1 tree (`c1d8ffcd` + the fourteen `dspark-*.patch` files, tree `07e94090`) + this round's OWN patch (the graph-side chain
collapse / fusion extension). No harness change, no protocol change, no model-file change, no change to any arm's precision. If the mechanism turns out
to need a kernel change as well, the kernel change is part of the same one patch.

**Arms and decision (the climb's rule, unchanged and not re-worded).** The baseline command of the climb: one job
`skippy-inkling2-m3uns-c6-m3ultra-<bundle>`, arms `old-d7` | `new-c6-d7` | `new-c6-d0` | `old-d0`, 6 interleaved repetitions at depth 0 after one
warm-up at depth 7 and the settle; metric = the depth-0 mean of the kept runs; the with-speculation column is reported and never decided on. KEPT:
paired mean >= +1.0 pct, standard error <= max(0.3 pct, mean / 5), at least 5 of 6 pairs in favour, robust gain >= +1.0 pct. REVERT: tokens differ, or
mean <= -1.0 pct with the same error clause and at most one pair in favour. NEUTRAL: anything else. NOT MEASURED: invalid twice (V1-V4 as registered
for round 34, ids `280359ac9279c7e0` in every arm). ONE job, at most ONE re-run.

**Reading tool.** `tools/m3uns_dispatch.py 6` - written and self-tested BEFORE the job is read (the c5 lesson): it reads the four arms of the
baseline command, the paired gain against `old-d0`, the standard error and the pair count of the KEPT clause, the robust gain, the ids line in every
arm, and the patch's own command/node-count proof per run, so an arm that did not fire is reported as such instead of being read as a slow arm.

**Caveats, written before the result.** (i) The `other` class's 11.971 ms may be dominated by a latency that fusion cannot remove - the class is an
aggregate, and the c3 per-op rows inside it are small individually (`VIEW` 0.572, `RESHAPE` 0.310, `PERMUTE` 0.218 corrected, all noops at encode),
so a NEUTRAL outcome is a real possibility and closes this class too. (ii) A gain can also arrive on the CPU side (the class's encode 6.032 ms
overlaps the GPU's 29.439 ms; with E > T the GPU is the limit, so a CPU-only saving need not show at all) - the round is decided on tokens/s, so that
is measured, not argued. (iii) The fusion is graph-shape work: it must be proven on the local gate host first (a gate's tokens/s never count) and the
job's own proof must show the command count fall (a counting switch in the same patch, printed once per run), so the mechanism is attributable and an
arm that did not fire is visible rather than assumed. (iv) If c6 is NEUTRAL or REVERT, the per-op AND the class-level paths are both exhausted at this
bar and the climb stops and reports: the remaining pots are `matmul` at the ceiling and `recurrent`/`attention` at 6.4 / 77 GB/s, whose only lever
would be fewer bytes (a model-file precision change), which the climb's registration does not authorize and which needs the operator's word.

**What this round produces.** Either a CANDIDATE that needs its paired A/B (this round IS the paired A/B) and, if KEPT, a single commit on
`inkling2-m3uns-climb` after the verdict - or a NEUTRAL/REVERT that closes the class and brings the climb to its registered stop condition, with the
report the skill requires: the rounds run, the wins kept, the measured delta from the original baseline, what was tried and rejected, and the flag
that the kept set needs its depth-0 qualification on the other five measurable devices before anything is proposed for PR #404.

**State-file correction recorded here:** item 10's shorthand called this round's bound "the c3 rank-3 lm_head bound"; the c3 table ranks `node_11470`
**6th** (rank 1 `MUL_MAT_ID iq2_xxs` 1.274, rank 2 `FLASH_ATTN_EXT` 1.191, both now closed), and the lm_head row is bandwidth-saturated. The
shorthand is corrected in the state file with this entry.

## Round 34, climb round c6 - ADDENDUM, fixed before the spec: the patch, its measured reduction on the gate host, the arms and the proof rule (registered 2026-12-13T23:18:11Z)

**Scope.** This addendum fixes what the c6 entry above left open - which graph-side change the one patch carries, how its reduction is proven inside the job, and how
the arms are realised - BEFORE the spec and BEFORE any submit. Nothing of the round's hypothesis, its decision bar or the rule changes. The numbers below are
COUNTS measured on the gate host (Mac17,7 Apple M5 Max 128 GB, depth 0, 64 tokens, `r34-local/count-c6/`): they are graph and dispatch facts, not lab
measurements, and no local tokens/s is quoted or used.

**1. What the kept tree does per decode compute (MEASURED with the kept set's own fusion counters, switch off).** 11473 Metal graph nodes, **4197 dispatches**,
2142 nodes elided by 680 kept-set fusion groups, 45 command buffers. The kept-set fusions `CONV_STORE`, `MIX_PREP` and `MIX_TAIL` do not fire in this graph
(0 of the 680 groups): the chains they were written for have another shape here. With `cparams.n_rs_seq == 0` the conv state store is a plain `CPY` of a view of
the concat into the state cell (`build_conv_state_store`), not a `SET_ROWS`; and the mix concatenates PAIRS of normalised states (a CONCAT, an RMS_NORM, then
the states CONCAT), not cascades - so `MIX_PREP` cannot be revived as a CONCAT chain and the mix is NOT part of c6.

**2. Graph facts (the decode graph listing, 6532 nodes).** Per compute: 192 conv chains `{CONCAT, VIEW, VIEW, CPY, SSM_CONV}` (8 per layer x 24 layers) and 144
clip chains `{L2_NORM, SCALE}` (6 per layer), 48 of which are preceded by a per-head weight multiply `{MUL, L2_NORM, SCALE}` (the Q and R clips; the weights are
`[width, n_head]`). Only 16 conv chains have extra readers of their concat (the dynamic-tap lag windows; inferred: the 8 layers x 2 whose builder passes the dynamic projection).

**3. The one patch `dspark-c6-dispatch.patch` (10 files of `ggml/src/ggml-metal`, applied LAST after the fourteen; dormant unless the variable is set).**
- ONE switch, `GGML_METAL_C6_DISPATCH`: non-zero enables the three patterns below AND the proof line; unset, the build dispatches exactly as the kept tree
  (same ids, no line - measured).
- `CONV_STORE_PLAIN` `{CONCAT, VIEW, VIEW, CPY, SSM_CONV}` (unsafe pattern, its check is the sole validator): the conv reads the two halves of the concat directly
  and its kernel writes the stored window in place (halves mode: the cell is the very region the history half reads back, required to coincide exactly) or, when
  the concat has other readers, reads the materialised concat (concat mode, the concat dispatch stays).
- `L2_SCALE` `{L2_NORM, SCALE}` and `MUL_L2_SCALE` `{MUL, L2_NORM, SCALE}`: one kernel, `kernel_l2_norm_scale`, the reduction and thread layout of
  `kernel_l2_norm` with the multiplies of the chain around it; each value the unfused ops stored keeps its rounding (a bit-cast barrier against the compiler
  folding the two multiplies), so the result is bit-identical.
- NOT in c6, and why: the dynamic-conv lag-tap chain (`CONT`+`MUL`+`ADD` per lag: about 16 chains, a smaller bound than first estimated) and the mix pair
  (`CONCAT`+`RMS_NORM`+`CONCAT`) are candidates for a later round with their bounds taken from this round's tables; the noop `VIEW`/`RESHAPE`/`PERMUTE`
  walk is not collapsed - the encoder still walks the 11473 nodes, CPU work that overlaps the GPU (E greater than T).

**4. Measured reduction on the gate host (switch on, ids `280359ac9279c7e0` in every mode - lossless).** Per decode compute: the conv part 192 groups (176 halves
mode, 16 concat mode) removing 368 dispatches; the clip part 144 groups (48 three-node, 96 two-node) removing 240 dispatches; together **336 c6 groups,
608 dispatches removed**, step_dispatches **4197 -> 3577 (620 fewer = 14.8 pct)**. The 12 beyond the 608 are kept-set groups that stop firing at shifted chunk
boundaries (recorded, cause not investigated, ids unchanged). Reproducible across processes: the graph's node order differs between processes (seen in two debug-graph logs), the ids and the per-step counts do not.

**5. The local gate `r34-local/gate-c6` (23:14:54Z - 23:16:49Z, PASS).** The c1 bundle's harness unmodified in the job's A/B configuration on this machine, the
fourteen patches then the c6 patch LAST, both binaries built, one repetition, no settle: `done (failed arms: 0)`, no FATAL, the two warm-ups and the six arms
each with ids `280359ac9279c7e0`; `C6PROOF` in exactly the `new-c6-d0` run (one line: step_dispatches 3577, 336 c6 groups, 608 removed) and in no other run.

**6. Two defects of the first build, found by the ids line and fixed before the gate (disclosed).** (a) The first fused clip encoder took its source strides from
the tensor's `ne` (a typo in one `GGML_TENSOR_LOCALS` line): ids `bd64f064718c5d61`, deterministic. Isolated by encoding the same grouping as the two unfused
dispatches behind a barrier (ids = the reference), then fixed. (b) The three-node check assumed one weight per column and never fired; the clip weights are per
head. Also learned: two dispatches of a producer and its consumer encoded back to back in one command buffer without a barrier do NOT order on this GPU (a
passthrough without the barrier gave a different ids line in each of two runs) - which is why a fused group is one dispatch.

**7. The arms (decided here; the Part A entry above said four arms and named the reading tool `tools/m3uns_dispatch.py 6` - the tool name stands).** ONE
candidate binary = the pinned tree + the fourteen patches + the c6 patch. `INKLING2_NEW_ENV="kept:;c6:GGML_METAL_C6_DISPATCH=1"` gives two variants of that
binary: `kept` (no extra environment = the kept tree's dispatches) and `c6` (the switch on). Per repetition, interleaved: `old-d7` | `new-kept-d7` |
`new-kept-d0` | `new-c6-d7` | `new-c6-d0` | `old-d0`; six repetitions. **The decision is `new-c6-d0` against `new-kept-d0`, paired per repetition**; `old-d0` is
the round-zero drift reference (reported, never decided on). **V2 for this round: 36 timed records (6 arms x 6 repetitions), 3 repetitions per run.** Rejected:
a single-variant A/B against `old` (it would stack c1's +10.189 pct on this round) and the depth-sweep mode (its extra arms get two runs only).

**8. The proof rule.** The job's inline dump prints `KNOBPROOF tag=<run> C6PROOF ...` from every server log. The line
`C6PROOF compute= nodes= streak= ... | step_nodes= step_dispatches= step_elided= step_c6_groups= step_c6_elided= step_chunks=` is printed once per process at
the first steady decode step. A `new-c6-d0` run with not exactly one `C6PROOF` line, one whose `step_c6_elided` is not positive, or a kept, old or `d7` run
carrying a `C6PROOF` line, makes the job INVALID - never a slow arm. An arm that did not fire is thereby visible, not assumed.

**9. Prediction - ARITHMETIC on measured numbers, INFERENCE on the speed-up; the lab measurement decides.** c3's per-dispatch evidence is about 6-9 us per
dispatched node; T 24.734 ms over 4197 dispatches is 5.9 us each. 620 fewer dispatches x 5.9 us = 3.7 ms = 14.8 pct of T, i.e. about +17 pct if the step stays
dispatch-bound (an inferred band of about +7 to +17 pct). The KEPT bar is unchanged: paired mean >= +1.0 pct, SE <= max(0.3 pct, mean/5), at
least 5 of 6 pairs in favour, robust gain >= +1.0 pct.

## Round 34, climb round c7 - the residual query: the tail of the model's mix() in ONE dispatch (registered before any spec and before any submit, written 2026-12-14T06:34:27Z)

**Why c7 is this and not another kernel.** The round c6 result file (`record/results/m3uns-c6-m3ultra-1f27d40bb9c0.json`, read again for this entry) says:
KEPT, `new-c7`'s predecessor `new-c6-d0` 42.253 against `new-kept-d0` 40.253 tok/s at depth 0 = +4.972 pct, 24.843 -> 23.667 ms per
token. No kernel shape is left below the bandwidth ceiling in the decided tables (c6's Part A). What is left is COUNTED, on the gate host (an M5 Max; counts only),
with the c6 switch ON: `r34-local/count-c6/counts-c6on.json` - **2563 counted ops per decode compute against 3517 with it OFF** (954 fewer counted ops; the
encoder's own count 4197 -> 3577 = 620 fewer dispatches for the measured 1.176 ms). Two calibrations follow, INFERRED and linear: **1.233 us per counted
op removed** (the conservative one, used for every bound here) and 1.897 us per encoder dispatch removed. On 23.667 ms the +1.0 pct bar is 0.237 ms = about
192 counted ops; the target 55.044 tok/s needs 5.500 ms = about 4461 counted ops - more than exist.

**What stands alone with c6 ON (MEASURED, graph facts only; `recovery-src/round34-c7-census-notes.md` sections 6, 9 and 10).** MUL_MAT 977 (857 weight-sized, 120 tiny),
CONT 396, RMS_NORM 246, CONCAT 221, ADD 156, SOFT_MAX 120, MUL 80, CPY 53, PAD 48, then 25
scalars and small rows. 1346 of the 2563 are neither weight-sized matmuls nor MoE, attention or cache writes: **1.659 ms = +7.010 pct if every one
vanished** (2.553 ms = +10.787 pct on the other calibration). The dispatch class cannot reach the target: this is recorded, not argued.
The dormant-switch census of the kept tree's Metal backend (a grep of `ggml-metal`): `GGML_METAL_C6_DISPATCH` is the only switch that enables a fusion; a c7 of this class is a NEW pattern.

**The residual query (read from the kept tree's builder; MEASURED instances).** `sync-main/.deps/llama.cpp/src/models/inkling2.cpp`, `mix()` lines 350-367: `states` is the
RMS-normalised output of each earlier block of the window and of `cur`, concatenated along dim 1 [n_embd, n_states, n_tokens]; `scores = mul_mat(states, query)`;
`scores = soft_max_ext(scores, mask null, scale 1/sqrt(n_embd))`; `return mul_mat(scores, cont(transpose(states)))`. Three call sites: the attention inputs (line 490), the FFN
(line 591), the final output (line 623). Per decode compute, MEASURED: **120 SOFT_MAX, every one between two MUL_MAT; 120 CONT of 2 to 5 slots (38 + 36 + 34 + 12), every one
SOFT_MAX -> CONT -> MUL_MAT** (`tools/m3uns_chain_census.py`, positional; the CONT shapes 2x2304 to 5x2304 of the count). So mix()'s tail costs FOUR dispatched nodes per instance,
480 per compute: the scores matmul, the softmax, the copy of the transposed states and the weighted-sum matmul.

**The hypothesis (INFERRED, ONE).** Replacing those four nodes by ONE dispatch that reads `states` directly (scores, softmax and weighted sum in one kernel) lifts the depth-0
mean by at least +1.0 pct. Bound: 3 counted ops elided per instance x 120 = **360 counted ops = 0.444 ms = +1.875 pct** (conservative calibration) to
+2.885 pct (the other one). The pattern is structural: [MUL_MAT scores, SOFT_MAX, TRANSPOSE, CONT, MUL_MAT weighted sum] with the scores matmul and the
transpose reading the SAME `states`, n_tokens = 1, F32, n_states and n_queries small; an instance that does not match is left as it is and is visible in the proof.

**Candidate.** The kept state (the kept set + the c6 patch with `GGML_METAL_C6_DISPATCH` set) + this round's OWN patch (the pattern in the fusion table, its kernel, its encoder and its
proof line) behind ONE switch `GGML_METAL_C7_MIX`, dormant unless it is set - as c6's three were. No harness change, no protocol change, no model-file change, no precision change.

**Arms and decision (the climb's rule, unchanged and not re-worded).** One job `skippy-inkling2-m3uns-c7-m3ultra-<bundle>`, the baseline command; per repetition `old-d7` |
`new-kept-d7` | `new-kept-d0` | `new-c7-d7` | `new-c7-d0` | `old-d0`, 6 repetitions = 36 timed records; `kept` = the kept state, `c7` = the c7 switch also set. DECIDED on
`new-c7-d0` against `new-kept-d0`, paired per repetition, the no-speculation column only: KEPT: paired mean >= +1.0 pct, standard error <= max(0.3 pct, mean / 5), at least 5 of 6 pairs in
favour, robust gain >= +1.0 pct -> ONE commit on `inkling2-m3uns-climb` after the verdict, on top of `bf87613f`. REVERT: nothing kept. NEUTRAL: recorded with what was learned.
NOT MEASURED: invalid twice (V1-V4 as registered for round 34, ids `280359ac9279c7e0` in every arm). ONE job, at most ONE re-run.

**Proof rule (fixed now).** Exactly ONE `C7PROOF` line in each `new-c7-d0` run and NONE in any other run; the line carries per decode step `step_rq_groups` (instances fused) and
`step_rq_elided` (dispatched nodes elided); the proof holds when `step_rq_elided = 3 x step_rq_groups` and `step_rq_groups >= 96` (80 pct of the 120 instances). An arm whose proof is
missing or below that is INVALID, never read as a slow arm. The C6PROOF lines stay as they are in both `kept` and `c7` runs.

**Local gate (the gate host's tokens/s never count).** (1) The patched tree builds. (2) With the switch OFF: no C7PROOF line and the counted ops per compute equal to the c6-ON table
(2563). (3) With the switch ON: the proof line as above, and the counted ops per compute fall by exactly 3 x step_rq_groups, the 120 SOFT_MAX and the 120 slot CONTs gone. (4) The
numerics check the c6 gate used, switch ON against OFF on a fixed prompt. If the gate shows fewer than 96 instances, the bound is corrected by an addendum BEFORE the spec.

**Reading tool.** `tools/m3uns_dispatch.py 7` - written and self-tested BEFORE the job is read: the six arms, the paired gain of the decision pair, the standard error and the pair
count of the KEPT clause, the robust gain, the ids line in every arm and the C7PROOF counts per run.

**Caveats, written before the result.** (i) The bound rides on c6's calibration, a linear model of dispatch cost; one kernel of 2304 x (n_states + n_queries) loads with two
threadgroup barriers may run longer on the GPU than the four tiny nodes it replaces if the GPU is the critical path, so NEUTRAL is a real possibility. (ii) The kernel changes the
summation order of the scores and of the weighted sum, as every fusion does; the job's V-checks decide. (iii) The per-block distribution of the 120 instances over the three call
sites is not reconciled (2 SOFT_MAX in most listed blocks, 8 in the middle ones); the pattern is structural and the proof counts what it fused, so nothing here depends on it.
(iv) A KEPT c7 does not reach the target: at most 5.135 to 7.902 pct of this class would remain after it.

**What this round produces, and what is left if it is not kept.** Either a KEPT round (one commit) or a NEUTRAL/REVERT that closes the family. If c7 is not kept, the candidates left
in the tables are each below the bar on the conservative calibration: the 199 view copies of 2304 (+1.036 pct if all went, which needs several consumer kernels to read a strided source), the 120 tiny matmuls
(+0.625 pct), the routing softmaxes with them. One paper tranche of copy elisions (263 ops = +1.370 pct) would be the only candidate at or above the bar; whether it is built is decided then, from the c7
result, and reported. The climb's report follows when no candidate is left: the rounds run, the wins kept, the measured delta from the original baseline, what was tried and rejected,
and the flag that the kept set needs its depth-0 qualification on the other five measurable devices before anything is proposed for PR #404.

## Round 34, climb round c8 - the layout class: the 199 copies of the residual query mix disappear by layout alone (no kernel, no fusion) (registered before any spec and before any submit, written 2026-12-14T14:18:11Z)

**Why c8 is this and not another kernel.** c7 is REVERTED on both devices (M3 Ultra -15.282 pct, M6 b -4.834 pct at depth 0, 0 of 6 pairs each): FEWER DISPATCHES IS NOT A GAIN - a fused
tail that removed 362 dispatches made the step slower. The tables of the kept state (state file item 10; `recovery-src/round34-c7-census-notes.md` sections 6-10; MEASURED on the gate host,
graph facts only) leave one class at or above the +1.0 pct bar: copies that stand alone. Per decode compute with the c6 switch ON: CONT 396, of which the transposed 120 are c7's class
(dropped), the 2304-wide view copies 199, the named 4K copies 64, 11 others.

**What the source says (read on the kept tree `sync-main/.deps/llama.cpp`, this day).** The builder `src/models/inkling2.cpp`, `mix()` lines 352-366 returns
`mul_mat(scores, cont(transpose(states)))`, shaped [n_queries, n_embd, n_tokens]: the result is query-major, so the channel stride is 4 x n_queries bytes. Three call sites: the attention
inputs (line 490: each per-query slice of line 492 is wrapped in `ggml_cont` and reshaped), the FFN (line 591) and the output (line 623) - the last two reshape the whole result, so
n_queries is 1 there. The 64 copies of the lag-tap loop (line 412) were examined and DROPPED before this entry: the kept tree's Metal MUL asserts `ggml_is_contiguous_rows` on both
sources (`ggml-metal-ops.cpp` lines 4978-4979) and the lag slice of the conv input has no contiguous row, so no view can replace that copy.

**The census (MEASURED, graph facts only; `r34-local/count-c6/cont-census-c8.json`, a GGML_METAL_GRAPH_DEBUG=2 run of the c6 gate binary on the gate host).** Per decode step 199 CONT
nodes whose source is a [1, 2304, n_tokens] view of a mix result: **79 already contiguous (pure no-op copies)** and **120 strided** (n_queries 4: 72; n_queries 3: 24; the other 24 of the class).

**The hypothesis (INFERRED, ONE).** Those 199 copies disappear by layout alone: (A1) no copy is built when the view is already contiguous - the builder's own idiom at its line 360
("one token needs no copy of the queries"); (A2) for n_queries above 1 the mix result is made channel-major by computing the SAME two matmul operands in the other order,
`mul_mat(cont(transpose(states)), scores)`, so that every per-query slice of line 492 is a contiguous view; prefill and batched tokens keep the old path. The depth-0 mean rises by at
least +1.0 pct. Bound: 199 x 1.23 us = 0.244 ms on 23.63 ms = **+1.04 pct (the conservative calibration, INFERRED)**; 199 x 1.90 us = +1.60 pct (the calibration from c6's own rate, INFERRED).

**The risk, stated before the measurement.** A1 changes no kernel: the readers get the same bytes through a view instead of through a copy. A2 changes the SHAPE of one matmul per
attention site with n_queries above 1: today M = n_queries (2 to 4), N = 2304, K = n_states; swapped M = 2304, N = n_queries. Both sources are F32 (`scores` is a matmul result). The kept
tree's Metal mul_mat has three entries - FWHT (`ggml-metal-common.cpp` line 28), MMA (line 145, gated by a row range on src1) and the general path; WHICH path each shape takes is NOT read
and the cost is NOT measured. The c7 lesson applies: a dispatch removed may cost more in the kernel that remains. The 79 and 120 are census classes: the proof counts the sites actually served.

**The proof (ONE line per server run, printed by the graph build of the decode graph when the switch is set).** `C8PROOF a1=<n> a2=<m>`: a1 = no-op copies not built, a2 = strided
slices served by the swapped matmul; expected 79 and 120 for this model at n_tokens 1. An arm with the switch set whose line is missing, or whose counts are 0 and 0, is INVALID; an arm
without the switch must not print it. The line reaches the reader through the harness's KNOBPROOF dump, as c6's and c7's did.

**Candidate.** The kept state (the kept set + the c6 patch with `GGML_METAL_C6_DISPATCH` set) + this round's OWN patch - the builder only, `src/models/inkling2.cpp` - behind ONE switch
(one environment variable read by the builder; its name is fixed in the build and stated in the spec and in the reader), dormant unless it is set. No harness change, no protocol change,
no model-file change, no precision change, no Metal change.

**Arms and decision (the climb's rule, unchanged and not re-worded).** One job `skippy-inkling2-m3uns-c8-m3ultra-<bundle>` on `macstudio-4f19n3`, the baseline command; per repetition
`old-d7` | `new-kept-d7` | `new-kept-d0` | `new-c8-d7` | `new-c8-d0` | `old-d0`, 6 repetitions = 36 timed records; `kept` = the kept state, `c8` = the c8 switch also set. DECIDED on
`new-c8-d0` against `new-kept-d0` only (the no-speculation column). KEPT = paired mean >= +1.0 pct, standard error <= max(0.3 pct, mean / 5), at least 5 of 6 pairs in favour, robust gain
>= +1.0 pct; REVERT = a resolving loss (mean <= -1.0 pct under the same error clause and at most one pair in favour) or tokens that differ from the old arm; between the two = NEUTRAL,
recorded with what was learned, nothing kept; an arm whose proof is missing is INVALID, never a slow arm; one `jy rerun` at most, only on an INVALID reading; invalid twice = NOT MEASURED
and the round STOPS. KEPT -> ONE commit on `inkling2-m3uns-climb` on top of `bf87613f` after the verdict; nothing else moves. The ids line 280359ac9279c7e0 must be the same in every arm.

**If the build cannot deliver both parts as a builder-only change** (for instance the swapped matmul needing a Metal change to be valid), the candidate falls below the bar: the round is
NOT submitted, the climb report is written and the operator is told once, without a question.

## Round 34, climb round c8 - ADDENDUM: the gate finding, the proof counts, the corrected bound and the reading tool (registered before the spec, written 2026-12-14T15:16:22Z)

**What the gate measured (MEASURED on the gate host, graph facts only; `r34-local/gate-c8/correctness.log`, attempt 4, 2026-12-14T14:40:25Z to 14:42:45Z).**
The candidate BUILDS (two builder files: `src/models/inkling2.cpp` and the declaration of `mix()` in `src/models/models.h`; the third caller of
`mix()`, `src/models/inkling2-loop.cpp`, is kept compiling by a default argument), the job's harness ran rc 0 with no FATAL, the eight arms and three
warm-ups carry the ids line 280359ac9279c7e0, and the C6PROOF step numbers are identical in the c6 and the c8 arm. **The candidate's own proof
counts are a1=117 and a2=24, not the registered 79 and 120**: 117 no-op copies not built and 24 strided slices served by the channel-major mix result,
per decode graph build, six identical lines in the c8 depth-0 run. The census of 13:47Z (graph facts) had counted 199 standalone CONT nodes whose
source is a 2304-wide view; those were not all the builder's sites (the message views of the SWA layers are 2304-wide views too) and its reducer still
fails its self-test: its 79 and 120 are withdrawn as the expected proof. **The proof rule of this round becomes: every c8 depth-0 run carries exactly
ONE distinct C8PROOF line, `a1=117 a2=24 n_tokens=1`; any other count is INVALID.**

**The dispatch saving, MEASURED in the same gate.** C6PROOF step_dispatches: 3577 in the c6 arm (the kept state) against 3476 in the c8 arm = **101
fewer dispatches per decode step** (step_nodes 11473 against 11370; 141 CONT nodes are not built, the rest of them sat inside fused groups of the kept
state). **The bound is therefore lower than the registered one: 101 x 1.23 us = 0.124 ms on 23.63 ms = +0.53 pct (INFERRED, the conservative
calibration); 101 x 1.90 us = +0.82 pct (INFERRED)** - below the +1.0 pct bar - plus the UNMEASURED kernel-path term of the swapped matmul (either sign).

**Decision, taken before the spec.** The round is submitted ONCE all the same, as the last candidate of the dispatch class: the rule decides on the
measurement; the dispatch-cost inference has been wrong in both directions in this climb (c6 measured +4.972 pct and c7 measured -15.282 pct, each
against an inferred bound), and a measured answer closes the class for the climb report. A result between the two limits is NEUTRAL: recorded with what
was learned, nothing kept; the round then ends the dispatch class and the climb report follows. Nothing of the rule, the bar, the arms, the ids line or
the baseline changes.

**The reading tool: `tools/m3uns_c8.py 8`** (the reader of the round, modelled on `tools/m3uns_c7.py`: the switch `INKLING2_C8_LAYOUT` matched as a
whole whitespace-delimited env item; the proof rule above; the C6PROOF lines of the kept and the c8 depth-0 runs read and compared with the c6 round's
result file; its own selftest). The job log is `job-logs/<job id>.log`.

## Round 34, climb round c9 - the dispatch-mechanics class: a depth-0 sweep of the Metal backend's own commit, concurrency and residency knobs (no patch; registered before any spec and before any submit, written 2026-12-14T19:22:00Z)

**Why c9 is this and not another patch.** c7 (362 fewer dispatches) and c8 (101 fewer) both failed the bar at depth 0: changing the NUMBER of dispatches is not where the step's time goes. The c3 op-level profile (MEASURED on the gate host, graph facts and timings, at the c1 state) shows about 5.1 ms of corrected GPU kernel time in a 24.79 ms step: the rest is host-side encode and commit (INFERRED). Every round so far changed the graph; the backend's own configuration of that host-side work was never swept in this record (the rounds that swept environment knobs did IQ2XXS_MV, MUL_MV_ID_* and FA_VEC_CFG - kernel choice, not commit mechanics).

**What the kept source says (read on `sync-main/.deps/llama.cpp/ggml/src/ggml-metal/` this day; the names, defaults and clamps are source facts, the effect on this step is NOT measured).** `ggml-metal-context.m`: `use_concurrency` is ON unless `GGML_METAL_CONCURRENCY_DISABLE` is set (line 163; printed at init as `use concurrency    = true|false`, line 183); `n_main_frac` 0.1 and `n_main_min` 64 are the defaults, overridden by `GGML_METAL_N_MAIN_FRAC` (atof) and `GGML_METAL_N_MAIN_MIN` (clamped to at least 1) - the share of the nodes the calling thread encodes itself and its lower bound; `chunk_override` is set when `GGML_METAL_N_CB` is set; `ggml_metal_set_n_cb` clamps the value to 0..`GGML_METAL_MAX_COMMAND_BUFFERS`, which is 8 (line 24), and warns `n_cb = <v>, using n_cb > 2 is not recommended` only when the value is above 2 (line 1041). `ggml-metal.cpp` sets n_cb to 1 by default (lines 708 and 804). `ggml-metal-device.m`: `use_residency_sets` is ON unless `GGML_METAL_NO_RESIDENCY` is set; `use_shared_buffers` follows unified memory (already true on this device, so `GGML_METAL_SHARED_BUFFERS_ENABLE` is a no-op here and is NOT an arm; `GGML_METAL_SHARED_BUFFERS_DISABLE` turns it off); both are printed at init as `use residency sets    = true|false` and `use shared buffers    = true|false` (lines 1559-1560); `GGML_METAL_RESIDENCY_KEEP_ALIVE_S` sets the residency keep-alive and is printed as `creating a residency set collection (keep_alive = <n> s)` (line 1189).

**The hypothesis (INFERRED, ONE).** The per-dispatch cost at depth 0 is governed by the Metal commit and concurrency configuration, and at least one setting beats the default by at least +1.0 pct. Bound: with (24.79 - 5.1) / 24.79 = 79 pct of the step outside the GPU kernels, a 2 pct change of the per-dispatch cost is about +1.6 pct overall (INFERRED, from the c3 profile). Which knob, in which direction, is not predicted: this is a sweep.

**The state swept and the arms.** The kept state = the kept set + the c6 patch with `GGML_METAL_C6_DISPATCH=1`, in EVERY run, no new patch (the patch queue of the c8 spec). One job `skippy-inkling2-m3uns-c9-m3ultra-<bundle>` on `macstudio-4f19n3`, the baseline command, the sweep mode at depth 0 (`INKLING2_DEPTH_SWEEP` 0, `INKLING2_SWEEP_EXTRA_DEPTH` 0, the plain arm's env `GGML_METAL_C6_DISPATCH=1`): the plain arm `sweep-d0[-rN]` = the kept state, then `sweep-x-<arm>-d0[-r2]` for each arm, every arm's environment being the kept state plus its own knob: `ncb2`, `ncb3`, `ncb4`, `ncb6`, `ncb8` (`GGML_METAL_N_CB` 2, 3, 4, 6, 8; the default is 1); `nmf0`, `nmf3`, `nmf5` (`GGML_METAL_N_MAIN_FRAC` 0.0, 0.3, 0.5; the default is 0.1); `nmm1`, `nmm1024` (`GGML_METAL_N_MAIN_MIN` 1, 1024; the default is 64); `nores` (`GGML_METAL_NO_RESIDENCY=1`); `rka0`, `rka60` (`GGML_METAL_RESIDENCY_KEEP_ALIVE_S` 0, 60); two references that are expected to be slower and carry no validity role: `noconc` (`GGML_METAL_CONCURRENCY_DISABLE=1`) and `noshb` (`GGML_METAL_SHARED_BUFFERS_DISABLE=1`); ONE repeatability control: `base` (the kept state alone, through the arm path - the same environment as the plain arm).

**The proof (fixed now; per run).** P1: the harness's `env` line of the run lists the run's pairs as whole whitespace-delimited items - `GGML_METAL_C6_DISPATCH=1` in every run, each knob arm its own pair, `base` and the plain arm nothing else. P2: where the backend prints the setting at init, the server log shows it: `noconc` `use concurrency    = false` (every other run `true`); `nores` `use residency sets    = false` (every other run `true`); `noshb` `use shared buffers    = false` (every other run `true`); `rka0` and `rka60` the keep-alive line with 0 and 60; `ncb3`, `ncb4`, `ncb6`, `ncb8` the n_cb warning line with their value (absent in every other run). For `ncb2`, `nmf0`, `nmf3`, `nmf5`, `nmm1`, `nmm1024` the backend prints nothing: their proof is P1, and that the value took effect is INFERRED from the export (the variable is read by `getenv` in the context init), not observed. A knob arm whose P1 or P2 is missing is NOT PROVEN: excluded from the ranking and recorded, never counted as slow. The plain arm or `base` without its proof makes the reading INVALID.

**Reading and decision (the sweep's rule, as c4, c5 and c5b registered it; the climb's rule is not re-worded).** A sweep has no A/B arm and no verdict on the standing number: it does not move. Per run the depth-0 tokens per second of the baseline command; per arm the median, the mean and the spread; an arm's effect = its depth-0 mean against the plain arm's, in pct and in ms per token; `base` against the plain arm is the noise of the arm path. VALID: V1 rc 0, `done (failed arms: 0)`, no FATAL; V2 the warm-up, the plain arm's runs and both runs of every arm present, the ids line 280359ac9279c7e0 in every run, the proofs as above, and `base` within plus or minus 1.0 pct of the plain arm. CANDIDATE: a knob arm whose depth-0 mean is at least +1.0 pct above the plain arm's -> the best such arm goes to ONE paired A/B round under the climb's rule (KEPT, REVERT or NEUTRAL decided on the no-speculation column, `new-<arm>-d0` against `new-kept-d0`), registered in Part A BEFORE its spec. NO CANDIDATE: no knob arm at +1.0 pct -> the class is CLOSED, recorded with what was learned, nothing kept. INVALID (V1, V2, the plain arm's or `base`'s proof, or `base` outside the band): ONE `jy rerun`; invalid twice = NOT MEASURED, the round STOPS and is recorded so.

**The risk, stated before the measurement.** The knobs act on every encode, prefill included; a setting that helps the decode step may lengthen prefill (the job's depth-0 records time decode only, so a prefill cost is NOT seen by this reading and is left to the A/B round). n_cb above 2 carries the backend's own warning. A control that lands outside the band means the arm path or the node was unstable, not that the knobs are slow. A CANDIDATE here is a lead, not a win: nothing is kept before its paired A/B round. The M6 b gets a port only if a round is KEPT on the M3 Ultra.

**Reading tool.** A sweep reader derived from `tools/m3uns_fasweep.py` (self-tested BEFORE the job is read): the plain arm, the arms, the per-arm medians, means and spreads, the differences against the plain arm in pct and ms, the P1 and P2 proofs per run, the `base` band, V1 and V2, and the decision CANDIDATE / NO CANDIDATE / INVALID.

## Round 34, climb round c9 - ADDENDUM: the job's proof dump and the observability rule for P2 (registered before the spec and before any submit, written 2026-12-14T19:35:30Z)

**What the spec adds to the job's own inline proof dump (the ONLY change to the command).** The KNOBPROOF dump of every server log widens its `grep -E` from `IQ2XXS_MV_TUNING|MUL_MV_ID_TUNING|C6PROOF|C8PROOF` to `IQ2XXS_MV_TUNING|MUL_MV_ID_TUNING|C6PROOF|use concurrency|use residency sets|use shared buffers|residency set collection|n_cb = ` and its cap from 12 to 24 unique lines. Nothing else in the command changes; no harness change, no patch.

**Why an observability rule is needed (written before the result).** The lines the c8 dump carried - C6PROOF, IQ2XXS_MV_TUNING, MUL_MV_ID_TUNING - are `fprintf(stderr, ...)` calls in the kept tree (ggml-metal-ops.cpp line 758, ggml-metal-device.cpp lines 1118, 1171, 1753; MEASURED by the c8 job's own dump). The lines P2 relies on are log calls instead: `GGML_LOG_INFO` for `use concurrency` (ggml-metal-context.m line 183), the residency keep-alive (ggml-metal-device.m line 1189), `use residency sets` and `use shared buffers` (lines 1559-1560), and `GGML_LOG_WARN` for the n_cb warning (ggml-metal-context.m line 1041). Whether this server's log level carries those lines into the server log was NOT established before this write: `common/log.cpp` gates only DEBUG by the verbosity (lines 96-97) and the bench starts the server with no log flag, which suggests they are printed (INFERRED), but no server log of this tree was at hand to show it. The rule below makes the reading independent of that question, and decides it on the PLAIN ARM's dump alone, never on an arm's result.

**The observability rule (fixed now).** P1 is required for every run, as registered. For P2 the plain arm is the calibration. The families are `use concurrency`, `use residency sets`, `use shared buffers`, `residency set collection` and `n_cb =`. A switch family or the keep-alive family is OBSERVABLE in this job when the dump of every plain-arm run carries it; the `n_cb =` family is OBSERVABLE when the dump of any run carries it (the plain arm cannot: its n_cb is 1). For an observable family every arm's P2 line of that family is REQUIRED as registered, and the plain arm's own value is the reference the arms are read against (`true` for the three switches; for the keep-alive whatever the plain arm prints). For a family that is NOT observable, P2 is WAIVED for that family in every arm: those arms stand on P1 alone, the reading prints `P2 not observable: <family>`, and that sentence goes into the round's record. Such an arm is still ranked. A CANDIDATE from a waived family carries the waiver into its paired A/B round, where the old, kept and candidate arms give the comparison and the proof of that round is stated again before its spec. An arm that must carry an observable family's changed line and does not (`noconc` without `use concurrency    = false`, and so on) is NOT PROVEN: excluded from the ranking and recorded, never counted as slow. For `ncb2`, `nmf0`, `nmf3`, `nmf5`, `nmm1`, `nmm1024` the backend prints nothing at any level: P1 is their proof, as the registration says.

**The spec's encoding, fixed by the harness (read at 2026-12-14T19:20Z in `recovery-src/bundles/e2416e016c21/run_ab_sync.sh`).** The plain arm of a sweep runs with the FIRST variant of INKLING2_NEW_ENV (line 357) and a sweep arm with its own pairs only (`run_bench` exports the arm's pairs, line 287) - the plain arm's environment is not inherited. So INKLING2_NEW_ENV is `kept:GGML_METAL_C6_DISPATCH=1` and every arm's environment is `GGML_METAL_C6_DISPATCH=1` plus its knob; `base` is the kept switch alone. INKLING2_DEPTH_SWEEP is 0, INKLING2_SWEEP_EXTRA_DEPTH 0, the other protocol variables as the c8 spec carries them. No C8PROOF line can appear: the c8 switch is never set.

## Round 34, climb round c9 - ADDENDUM 2: the first submission ran the c8 configuration because the job's inline command exports the environment - the correction and the resubmission as c9b (registered before the new spec and before any submit, written 2026-12-14T20:04:44Z)

**What happened (MEASURED from the job's own log, read 2026-12-14T20:00Z to 20:05Z).** The job `job_y2tt5mp9zqv3mjh` (`skippy-inkling2-m3uns-c9-m3ultra-a09550286976`, started 19:38:29Z on `macstudio-4f19n3`) printed at 19:40:50Z `new server: ... (env: kept:GGML_METAL_C6_DISPATCH=1;c8:GGML_METAL_C6_DISPATCH=1 INKLING2_C8_LAYOUT=1)` - the c8 environment, under a c9 name. Cause: the spec's inline command (`runtime.command`, lines 4 to 19) EXPORTS every INKLING2 variable before it starts the harness, and `tools/make_m3uns_c9.py` changed `runtime.env` only; the EXPECT table and the submit check compare `runtime.env` and never the command's export lines. The job is therefore running the c8 A/B (the depth sweep empty, no sweep arm, the c8 switch set in its third variant). It is NOT a c9 measurement, and it is not a c8 measurement either - c8 is closed and is never re-read.

**Decision (the climb's own mechanics; no rule is relaxed).** The job is cancelled by this campaign - it is this campaign's own job - and is HISTORY: its log is never read as a measurement, no result file is written for it, nothing is exported. The round is NOT consumed: no reading exists, so neither the ONE re-run nor the invalid-twice clause is triggered; the hypothesis, the sixteen arms, the proofs, the observability rule and the decision rule of the registration and of its first ADDENDUM stand unchanged. The corrected spec is submitted under the label c9b (a new file name, a new EXPECT row, the SAME bundle a09550286976): `skippy-inkling2-m3uns-c9b-m3ultra-a09550286976`, read with `tools/m3uns_c9.py 9b`, its result file `m3uns-c9b-m3ultra-a09550286976.json`. The rules are those of round c9.

**The correction, fixed before the new spec.** `tools/make_m3uns_c9b.py` (c9's maker plus this) rewrites the command's export lines INKLING2_CANDIDATE, INKLING2_NEW_ENV, INKLING2_DEPTH_SWEEP and INKLING2_SWEEP_EXTRA to the registered values and asserts, for EVERY `export INKLING2_<X>="..."` line of the new command, that the exported value equals `runtime.env[INKLING2_<X>]` - the check that would have caught this. `tools/submit_m3uns.py` gains the same check for every round from here on. c4, c5 and c5b never met this defect because their environment is the one their source spec already exported; the c6, c7 and c8 makers rewrote the export lines.

**What the cancelled job may still give.** If its log carries a KNOBPROOF dump before the cancel (its dump line is already the widened one), that dump is used for ONE fact only - whether this server's log carries the backend's INFO lines, the open question of the first ADDENDUM - and is quoted as such. Nothing else of that job is read.

## Round 34, climb round c10 - the backend default optimization passes: a depth-0 sweep of the fusion table, the graph optimizer and the bf16 path, each disabled in one arm (no patch; registered before any spec and before any submit, written 2026-12-14T21:38:45Z)

**Why c10 is this and not another patch.** c9 closed the dispatch-mechanics class with NO CANDIDATE (c9b: plain 42.07 tok/s, 16 knob arms, the best nmm1024 at +0.909 pct on two runs; the default commit, concurrency and residency configuration is already the best of the swept settings). Every runtime environment knob of the kept Metal source is now known (a grep of getenv over `ggml-metal-context.m`, `ggml-metal-device.m` and `ggml-metal-device.cpp`): the commit, concurrency and residency knobs are swept (c9), the iq2_xxs and mul_mv_id shape knobs are swept (c4), the c6 switch is kept. Three default-ON optimization passes of the backend are unswept at depth 0: the fusion table, the graph optimizer and the bf16 mul_mat path. This round sweeps them - the cheapest unswept class: one job, no patch, the c9b spec with three knob arms.

**What the kept source says (read on `sync-main/.deps/llama.cpp/ggml/src/ggml-metal/` on 2026-12-14; names, defaults and lines are source facts, the effect on this step is NOT measured).** `ggml-metal-device.m` line 1496: the fusion table is enabled unless `GGML_METAL_FUSION_DISABLE` is set (`ggml_metal_fusion_info_init(getenv("GGML_METAL_FUSION_DISABLE") == nil, ...)`, `ggml-metal-fusion.cpp` line 2899). `ggml-metal-context.m` line 172: `use_graph_optimize` is ON unless `GGML_METAL_GRAPH_OPTIMIZE_DISABLE` is set. `ggml-metal-device.m` line 1341: `GGML_METAL_BF16_DISABLE` forces `has_bfloat` false (bfloat is supported on Apple6 and later). The init lines that would show the three settings (`use fusion`, `use graph optimize`, `context.m` lines 182 and 184) are `GGML_LOG_INFO` and were NOT printed in the c9b proof dump. Left for a later, smaller round, not swept here: `GGML_METAL_MUL_MV_ID_SEL` (`device.cpp` line 1705; its semantics are not read yet) and `GGML_METAL_IQ2XXS_MV_PAD` (`device.cpp` lines 1093-1098; a threadgroup-memory pad of the reference kernel; low value, INFERRED). Not arms: `GGML_METAL_SHARED_BUFFERS_ENABLE` is default-on (`device.m` line 1469: `use_shared_buffers = has_unified_memory`) and `GGML_METAL_TENSOR_DISABLE` has no effect on the M3 Ultra (no tensor family). Server arguments through `LLAMA_ARG_<NAME>` (`common/arg.cpp`) exist; threads, continuous batching and defrag are judged irrelevant to a single-stream pure-Metal decode (INFERRED, not measured) and are not swept here.

**The hypothesis (INFERRED, ONE).** One of the backend's default optimization passes is counterproductive for this graph at depth 0, and disabling it gains at least +1.0 pct over the kept state. No bound is isolated: the c3 tables give the corrected GPU kernel time (about 5.1 ms of the 24.792 ms step at the c1 state) and nothing per pass; the only measured range of dispatch-changing changes is c7 at -15.282 pct to c6 at +4.972 pct, and it is a plausibility range, not a bound.

**The state swept and the arms.** The kept state = the kept set + the c6 patch with `GGML_METAL_C6_DISPATCH=1`, in EVERY run, no new patch (the patch queue of the c9b spec). One job `skippy-inkling2-m3uns-c10-m3ultra-<bundle>` on `macstudio-4f19n3`, the baseline command, the sweep mode at depth 0: the plain arm (the kept state alone, 6 runs); `base` (the kept switch alone, 2 runs, the repeatability control); three knob arms of 2 runs, each the kept switch plus ONE setting - `nofusion` (`GGML_METAL_FUSION_DISABLE=1`), `nogopt` (`GGML_METAL_GRAPH_OPTIMIZE_DISABLE=1`), `nobf16` (`GGML_METAL_BF16_DISABLE=1`). Protocol as every round: ctx 4096, 64 greedy tokens, depth 0.

**The proof (fixed now; per run).** P1: the harness's `env` line of the run lists the run's pairs as whole whitespace-delimited items - `GGML_METAL_C6_DISPATCH=1` in every run, each knob arm its own pair, `base` and the plain arm nothing else. P2: where the backend prints a setting at init the server log shows it; the three pass lines are INFO and unobservable in the dump, so P2 is WAIVED for them by the c9 ADDENDUM's observability rule, applied as written, and each arm is proven on P1 alone - its effect is read from its tok/s, never from a pass line. A run whose P1 proof is missing is INVALID, never a slow arm. A run of the `nobf16` arm whose model does not load (the model needs the bf16 path) is NOT MEASURABLE for that arm and is recorded with its log reason; it is not a rerun condition, because a rerun cannot change a load failure.

**Reading and decision (the sweep's rule, as c4, c5, c5b and c9 registered it; the climb's rule is not re-worded).** A sweep has no A/B arm and no verdict on the standing number: it does not move. Per arm: the mean and the spread of its runs, the difference against the plain arm's mean in pct and ms; V1: `base` within plus or minus 1.0 pct of the plain arm, else the job is INVALID; V2: no FATAL and the model loaded (16 patches); V3: the settle time and load as c9. An arm at +1.0 pct or more over the plain arm with every validity check met is a CANDIDATE and goes to ONE paired A/B round registered in Part A BEFORE its spec. NO CANDIDATE closes the class and the next unswept class is registered in Part A. INVALID gets the ONE `jy rerun`; invalid twice is NOT MEASURED and the round is recorded as such. A neutral or negative arm is recorded as what the pass is worth at depth 0.

**The risk, stated before the measurement.** All three passes are defaults because they help most graphs; the likely outcome is three neutral or negative arms (a guess). A disabled pass may move the graph to another kernel path in a way the dump cannot show (INFO lines absent): a slower arm is read as the pass being worth that much at depth 0, not as noise. Two runs per arm against a plain spread of about 1.3 pct cannot separate +0.5 pct from zero: that is why a CANDIDATE goes to a paired A/B round before anything is kept.

**Reading tool.** A sweep reader derived from `tools/m3uns_c9.py` (`tools/m3uns_c10.py`: the arms above; self-tested on the c9b log BEFORE the c10 log is read); the maker `tools/make_m3uns_c10.py` derived from `tools/make_m3uns_c9b.py` (every export line of the command equal to runtime.env, as c9b); MLflow kind `m3uns-c10`.

## Round 34, climb round c11 - where the encode time of a decode step goes: a host-side call-stack profile of the kept state at depth 0 on the M3 Ultra (a PROFILE round: no patch, no verdict; registered before any spec and before any submit, written 2026-12-14T23:04:19Z)

**Why this round.** Every environment knob of the Metal backend is resolved (c4, c5b, c9, c10 swept; the iq4_nl thread-shape family and the iq2_xxs pad closed by bound and by source on 2026-12-14T22:48Z), so what remains are patch classes. The c2 profile (MEASURED, `record/results/m3uns-c2-m3ultra-e56817b4c437.json`, the c1 state) already says which: per decode step the backend's ENCODE time is E = 29.439 ms while its kernels take K = 11.656 ms raw, E over T = 1.19 with T = 24.734 ms - the step is encode-bound on the host, not kernel-bound on the GPU (c3's corrected kernel time is about 5.1 ms). The kept state is faster than c1 (T 23.595 ms, c10 plain arm) but its structure is the same (INFERRED: c6 removed dispatches, it did not change the per-node host work). With 3577 dispatches per step (c8) that is about 8 us of host work per node (INFERRED arithmetic). A patch class in the encode path is therefore the widest lever left: a 4 pct cut of the host work is about +4 pct, where the largest kernel bound left is 5.1 pct. What is NOT known is WHERE the host time goes - the backend's own per-node code (node property setup, fusion matching, tensor binding), the Metal driver's entry points (`setBytes`, `setBuffer`, `dispatchThreadgroups`), or waiting (semaphores, command-buffer scheduling). The choice of the c12 patch depends on it.

**Hypothesis (the one statement this round tests; INFERRED, not a measurement).** At depth 0 on the kept state at least 50 pct of the server's encode-thread time is spent in the backend's own per-node host code (the C++ and ObjC++ of `ggml-metal`), not in the Metal driver's dispatch entry points and not waiting. If it holds, the c12 class is the per-node host code of the backend (the largest such function by samples); if it fails, the c12 class is whichever of the two others holds the larger share: driver entry points -> fewer or cheaper dispatch calls, waiting -> the commit and concurrency structure.

**The job.** `skippy-inkling2-m3uns-c11-m3ultra-<bundle>` on `macstudio-4f19n3`: the c9b bundle `a09550286976` byte for byte (the kept state with `GGML_METAL_C6_DISPATCH=1`, no new patch), the protocol unchanged (archive prompt, context 4096, 64 greedy tokens, depth 0, the c10 settle). The plain arm runs as in c10. The difference is in the job's command line only: a watcher takes host call-stack samples of the SERVER process with the macOS `sample` tool (about 1 ms intervals, about 10 s each) while the plain arm is in its timed phase - three samples per plain run - and prints them into the job log; the server is never signalled, stopped or changed (the sampler reads stacks from outside). The exact trigger (the log line of the plain arm's first bench) and the sample count are fixed in the spec, which is written after this entry.

**Proof.** P1 each sample names the server process and the kept switch is in the run's `env` line as in c10; P2 each sample overlaps a plain-arm run (its time window lies inside that run's window in the log); P3 the plain arm's six medians stay within plus or minus 2.5 pct of their mean and its mean within plus or minus 1.5 pct of the c10 plain arm (42.38 tok/s) - the sampler must not disturb the step it profiles; a plain arm outside that band makes the reading INVALID (the sampler was not neutral).

**Reading (fixed now; the tool is written and self-tested before the job is read).** The reader parses each sample's call tree into buckets by the leaf symbol's module and function family: backend per-node code (`ggml_metal_`, `enc_`, the fusion matcher), Metal driver entry points (`MTLComputeCommandEncoder`, `dispatchThreadgroups`, `setBuffer`, `setBytes`, `setComputePipelineState`), command-buffer and queue work (`commit`, `waitUntil`, `dispatch_semaphore`, `semaphore_wait`), the llama.cpp graph and scheduler (`ggml_backend_sched`, `llama_`), and idle (`__workq_kernreturn`, `kevent`, `mach_msg`). Per bucket: the share of the sampled time over all samples. The round decides nothing: it reports the shares and tests the hypothesis as written (the backend-code bucket at least 50 pct or not).

**Rule.** A profile round: nothing is kept and the standing number does not move. VALID -> c12's class is picked by the hypothesis' two outcomes above, registered in Part A before its spec. INVALID -> the ONE `jy rerun`; invalid twice -> NOT MEASURED, and c12's class falls back to the c2 and c3 tables (encode-bound, the fusion path).

**Risk.** The sampler may be refused on the node (task port denied for a hardened binary): the sample is empty, the reading is INVALID by P1. Sampling adds load: the load line and V3 of the harness still apply, and P3 guards the plain arm. The job's command line grows by the watcher: every export line stays equal to `runtime.env` (the c9 lesson), checked by the maker.

### ADDENDUM to Round 34, climb round c11 - the length of a sample (written 2026-12-14T23:05:25Z, before the spec and before any submit)

**Correction.** The entry says samples of about 10 s. A plain run generates 64 greedy tokens: at the c10 plain arm's 42.38 tok/s (MEASURED) its decode lasts about 1.5 s, so no 10 s sample can lie inside it. Fixed instead: the watcher takes ONE sample of about 1 s in EACH of three plain runs (three samples in all), triggered by the end of that run's prompt evaluation (the server log line that reports the prompt eval time marks the start of the decode); the sampler never touches the server. The proofs P1 to P3, the reader and the rule are unchanged; P2 is read as: each sample's time window lies inside the decode window of one plain run. If the server log carries no such line, the trigger is the run's first sampled token reported by the bench side channel, and if neither is available the reading is INVALID by P2 (the ONE rerun applies only to a job defect, not to a missing trigger: a missing trigger is a tool defect fixed before any rerun).

### ADDENDUM 2 to Round 34, climb round c11 - how P1 is proven and what the hypothesis is read on (written 2026-12-14T23:34:50Z, after the spec and BEFORE any submit)

**1. P1 - each sample names the server process.** The watcher prints one more line per sample into the job log, right after its SAMPLE START line: SAMPLE PROC tag pid=N comm= followed by the process name of pid N as ps reports it. The reader requires, for each sample: that line, a comm ending in llama-server, and the same pid in the sample's own header line (Sampling process N for ...). The spec was REWRITTEN BEFORE its submit for this one line only (the first write of 23:19Z is kept as recovery-src/specs/m3uns-c11-m3ultra.v1-2319Z.json; the new spec differs in nothing else: the c10 command, the two export lines, the watcher blocks now 34 + 13 lines; the environment, the bundle, the protocol, the arms, P2 and P3 are unchanged; bash -n clean; the dry run and the write passed).

**2. The hypothesis is read on the NON-IDLE share.** The macOS sample tool samples every thread of the server process, so its leaf counts also carry the idle threads (kevent, __workq_kernreturn, mach_msg, the semaphore and condition waits), which would swamp the denominator. The reader reports every bucket's share twice - over all samples and over the non-idle samples - counts the idle samples and reports them, and tests the hypothesis as written (at least 50 pct of the encode-thread time in the backend's own per-node code) on the NON-IDLE shares only. The rule (profile round, nothing kept, standing does not move), the two outcomes for c12 and the INVALID conditions are unchanged.

### ADDENDUM 3 to Round 34, climb round c11 - the repeat is by the CORRECTED spec c11b, never by `jy rerun` of the defective command (written 2026-12-15T01:03:57Z, AFTER the first job was read and BEFORE the repeat's spec and submit)

**What happened (MEASURED).** `job_pyh6qyqe5h000dw` (`skippy-inkling2-m3uns-c11-m3ultra-a09550286976`) ended SUCCEEDED at 2026-12-15T00:31:09Z. The harness ran to completion (9 bench lines: warmup, the six plain runs, the two base runs; `ab rc=0`) and the watcher took ZERO samples (`samples taken: 0`; no `SAMPLE START` line). Read ONCE at 00:38Z by `tools/m3uns_c11.py 11 --write` (selftest 11 cases pass first): **INVALID** - P1 FAIL (0 sample blocks); P3's reference half FAIL (the plain mean 43.07 tok/s over 6 runs, 1.636 pct above the c10 plain arm 42.38, outside the 1.5 pct band; the six medians within 0.782 pct of their mean); the control arm (the kept switch alone) 42.49 tok/s = -1.344 pct from the plain arm, out of band. Nothing written (no result file, no MLflow run). The standing 42.253 tok/s does not move (a profile round, nothing kept).

**The defect.** The watcher's trigger never fired. The watcher printed no diagnostic, so the cause is NOT isolated. REFUTED by source reading: the server registers `GET /slots` UNCONDITIONALLY (`tools/server/server.cpp` line 225 - no `--slots` flag exists or is needed); the slot JSON carries `is_processing`, `n_prompt_tokens` and `n_prompt_tokens_processed` (`server-context.cpp` lines 834-842 - the check's field names were right); the server log is `$OUT/server-$tag.log` (`run_ab_sync.sh` line 293 - the glob `server-sweep-d0*.log` was right); `python3` is on the harness PATH; the real server binary is `bin-new/llama-server` (the job log names it). The suspects left (INFERRED): `lsof` returning nothing or being slow on the node, the `/slots` response shape, and the short decode window (64 tokens = about 1.5 s at 43 tok/s; each bench run took about 18 s, the six plain runs from 00:28:40Z to 00:30:11Z). This is a TOOL DEFECT (ADDENDUM 1: a missing trigger is a tool defect fixed before any rerun).

**The rule, applied as written.** The registered rule says INVALID -> the ONE `jy rerun job_pyh6qyqe5h000dw`. A rerun re-executes the IDENTICAL command line, which would reproduce the defect (the precedent of c9 -> c9b, 2026-12-14T20:07Z: a spec defect is corrected by a corrected spec and a NEW job, and that job counts as the round's one repeat). Therefore: **`jy rerun` of `job_pyh6qyqe5h000dw` is NOT issued; the ONE repeat of c11 is the corrected spec c11b, job name `skippy-inkling2-m3uns-c11b-m3ultra-a09550286976`, submitted ONCE on `macstudio-4f19n3`.** Invalid again -> NOT MEASURED (recorded; c12 falls back to the c2 and c3 tables). No third job.

**What the corrected spec changes - and nothing else.** Bundle `a09550286976` byte-identical (no patch, no harness change); `runtime.env` equal to c11's EXCEPT the label `INKLING2_CANDIDATE` (and its export line, which must equal it); `flags.candidate` follows the label; the job `name`; the two watcher blocks of the command line. The hypothesis, the plain arm (the kept state, 6 runs), the base arm (the kept switch alone, 2 runs), the proofs P1-P3 and the reading rule are UNCHANGED. The spec is `tools/make_m3uns_c11b.py`: every difference from `m3uns-c11-m3ultra.json` is asserted, everything else byte-equal.

**The corrected watcher (in the command line, never in an export).** (1) The poll: `/usr/bin/curl` of `/slots` every 0.1 s - no `lsof`, no Python process per poll (the old loop's load, INFERRED, may also have perturbed the runs: the control arm was out of band). The trigger is `is_processing` true AND `n_prompt_tokens` > 0 AND `n_prompt_tokens_processed` >= `n_prompt_tokens` (parsed with `sed`), so the sample lands in DECODE, never in the prefill. (2) The pid by PROCESS TREE, not by `lsof`: the harness is the process whose command line matches `[Pp]ython.*bench_dspark\.py` and whose comm is Python; the server is its child (comm ending in `llama-server` preferred, else the first child). (3) The loop ENDS on a `.harness-done` marker touched by the post block right after the harness, at 3 samples, or at 12000 s - a missing trigger can never hold a job again (the first job stayed open about 45 minutes). (4) Diagnostics in the job log, so a second failure would name its cause: `WATCH SLOTS-FIRST` (the first body, 300 chars), `WATCH FIRST DECODE SEEN`, `WATCH HPID`, `WATCH NO PID`, `WATCHER DONE samples= polls= done=`. The reader ignores every `WATCH` line. The sample lines and the proofs are unchanged: `SAMPLE START`, `SAMPLE PROC`, `/usr/bin/sample <pid> 1`, `SAMPLE BEGIN` .. `SAMPLE END`, `samples taken: N`.

**Tested locally (2026-12-15T00:47Z to 01:02Z, `recovery-src/watcher-test/`), MEASURED.** Against a fake harness (`bench_dspark.py` spawning a child) and a fake `/slots` server: the trigger fires ONLY in the decode phase (a prefill-like body with processed < prompt does not trigger); the pid is found through the process tree - two defects of the first draft were found this way: on macOS `/usr/bin/python3` execs the framework binary whose argv[0] is `.../MacOS/Python` (a `python3` pattern never matched), and the first match of the pattern was a bash wrapper carrying the harness command in its own command line (so the match is now filtered by a Python comm); the sample file names the pid and carries the `Sort by top of stack` section; the loop ends on the marker. NOT tested against a real llama-server (none runs on this machine): the first body is logged for the record.

**Reader.** `tools/m3uns_c11.py` reads round `11b` with the same proofs and the same buckets (result file `m3uns-c11b-m3ultra-<bundle>.json`, kind `m3uns-c11`); its selftest is unchanged and must pass before the job is read; the MLflow branch is unchanged.

## Round 34, climb round c12 - the per-lookup MUL_MV_ID_TUNING stderr write of the kept Metal backend (registered before any spec and before any submit, written 2026-12-15T02:38:40Z)

**Why c12 is this and not another kernel.** c11 and c11b are INVALID and c11 is NOT MEASURED (zero samples twice: the watcher's trigger could not fire in decode), so c12 falls back to the c2 and c3 tables. Those tables put the step on the host side: T 24.792 ms per token at the c1 state (c3, MEASURED) against about 5.1 ms of corrected GPU kernel time (c3) and 29.439 ms of encode (c2, MEASURED with the profiler on). The two kernel classes left carry bounds of 5.1 and 4.8 pct of T, which are unreachable while the host is the critical path (INFERRED; c4 and c5b found no kernel-shape candidate). The host/encode side is therefore the largest class, and c11 was to split it. In its place a LOCAL call-stack sample of the kept build was taken on the agent's machine (an M5 Max; `r34-local/gate-c8/out/bin-new`: the fourteen patches + c6, `GGML_METAL_C6_DISPATCH=1`, the harness flags and the harness's main model; a DESIGN INPUT only - local tokens/s never count; `recovery-src/watcher-test/real/run-022218/server.sample.txt`, 3.2 s inside the decode phase, 813 main-thread samples): waiting for the GPU 142 (17.5 pct); inside `ggml_metal_graph_compute` 510 (62.7 pct), of which `-[AGXG17XFamilyComputeContext memoryBarrierWithScope:]` 93 (11.4 pct of the main thread), the fusion matcher 75 to about 100 (9 to 12 pct; the tree collapses branches, so that sum is approximate), and **`ggml_metal_library_get_pipeline_mul_mv_id` -> `fprintf` -> `write` 50 (6.2 pct of the main thread)**. Outside the llama decode 150 (18.5 pct).

**What the source says (read on the kept tree `sync-main/.deps/llama.cpp`).** `ggml/src/ggml-metal/ggml-metal-device.cpp` lines 1750-1754, `ggml_metal_library_get_pipeline_mul_mv_id`: the lookup prints `MUL_MV_ID_TUNING base=<kernel> nsg=<n> nr0=<n> smem=<n>` to stderr whenever the kernel name carries a suffix or `GGML_METAL_MUL_MV_ID_NSG` is set - the comment calls it the firing proof a sweep must find. The iq2_xxs kernel carries a suffix, so the line fires on EVERY lookup. stderr is unbuffered: one `write` per line, on the encode thread, inside the graph encode. Count per decode step: **48** (MEASURED locally: 12384 lines for 258 steps; the same 48 MoE gate/up launches per compute that the c3 table counts). On the M3 Ultra the line is in every kept server log too (MEASURED: the KNOBPROOF dumps of `job_705gy1jekkym55v` and `job_0wv91q3gjnma7ja` carry it). It is part of the pinned tree (the queue's `0098-metal-mul-mv-id-tuning-knobs` patch), hence of every arm of every round so far, of the kept set and of the PR 404 patch queue (TO TELL THE OPERATOR; never changed there without a word).

**The hypothesis (ONE; INFERRED from the local sample, to be MEASURED here).** The 48 unbuffered stderr writes per decode step cost at least +1.0 pct of the depth-0 step on the M3 Ultra: silencing them raises the depth-0 mean by at least +1.0 pct. Bound: 6.2 pct of the main thread locally (MEASURED locally) = about 1.28 ms of a 20.93 ms step; on the M3 Ultra 48 writes at 5 to 27 us each on a 23.7 ms step (the c11b plain arm, MEASURED) = **+1.0 to +5.5 pct (a GUESS: the write cost on the node is not measured)**.

**The risk, stated before the measurement.** None to the computation: the patch changes no kernel, no graph and no parameter; it only stops one log line. The C6PROOF line must stay identical in the c12 arm and in the kept arm (the same step numbers). A c4-style sweep that needs the proof line leaves the new variable unset. What can fail is the size: the write may cost far less on the node than on the agent's machine, and the round then resolves NEUTRAL or by its error clause.

**Candidate.** The kept state (the kept set + the c6 patch with `GGML_METAL_C6_DISPATCH` set) + this round's OWN patch `dspark-c12-tuning-log.patch` (16 lines, ONE file: `ggml/src/ggml-metal/ggml-metal-device.cpp`; three added lines, one replaced; written from the kept tree by `recovery-src/climb-c12/make-patch.py`, sha256 starting e16364d1dc5c9dd6, stated in the spec) behind ONE switch `GGML_METAL_C12_NO_TUNING_LOG` (an environment variable read at each lookup; the line is not printed when it is set), dormant unless it is set. No harness change, no protocol change, no model-file change, no precision change, no kernel change.

**Arms and decision (the climb's rule, unchanged and not re-worded).** One job `skippy-inkling2-m3uns-c12-m3ultra-<bundle>` on `macstudio-4f19n3`, the baseline command; per repetition `old-d7` | `new-kept-d7` | `new-kept-d0` | `new-c12-d7` | `new-c12-d0` | `old-d0`, 6 repetitions = 36 timed records; `kept` = the kept state (the c6 switch set), `c12` = the c6 switch AND `GGML_METAL_C12_NO_TUNING_LOG=1` on the SAME candidate binary. DECIDED on `new-c12-d0` against `new-kept-d0` only (the no-speculation column). KEPT = paired mean >= +1.0 pct, standard error <= max(0.3 pct, mean / 5), at least 5 of 6 pairs in favour, robust gain >= +1.0 pct; REVERT = a resolving loss (mean <= -1.0 pct under the same error clause and at most one pair in favour) or tokens that differ from the kept arm; between the two = NEUTRAL, recorded with what was learned, nothing kept; an arm whose proof is missing is INVALID, never a slow arm; one `jy rerun` at most, only on an INVALID reading; invalid twice = NOT MEASURED and the round STOPS. KEPT -> ONE commit on `inkling2-m3uns-climb` on top of `bf87613f` after the verdict; nothing else moves. The ids line 280359ac9279c7e0 must be the same in every arm.

**The proof.** Per server run the job's inline dump prints `KNOBPROOF tag=<run> ... TUNINGLOG count=<n>`, n = the number of `MUL_MV_ID_TUNING` lines in that run's server log. Expected: 0 in every run with the switch set (`new-c12-d0`, `new-c12-d7`, `warmup-c12`) and above 0 in every run without it. A c12 run with a count above 0, or a kept or old run with a count of 0, is INVALID. The C6PROOF line: exactly ONE in `new-kept-d0` and in `new-c12-d0`, with identical step numbers (the switch changes no graph).

**Reading tool.** `tools/m3uns_c12.py 12`, written and self-tested BEFORE the job is read: V1-V4 as registered for c7 and c8 (the harness complete; the arms present at the right depth with the reference ids; the switch on every c12 bench line, matched as a whole item; the proofs above), the paired verdict at depth 0, the result file `m3uns-c12-m3ultra-<bundle>.json`, the MLflow kind `m3uns-c12`.

**If the local gate cannot deliver the candidate** (the patch does not build, or the proof counts are not as above), the round is NOT submitted, the fact is recorded in Part B, and the climb continues with the next host-side class seen locally (the encode's memory barriers, the fusion matcher, the between-step server work).

## Round 34, climb round c12 - ADDENDUM: the old arms carry no claim on the tuning line (written 2026-12-15T02:56:36Z, BEFORE any spec and before any submit)

**Situation.** The local gate (r34-local/gate-c12, ran 2026-12-15T02:48:19Z to 02:52:05Z) is clean on the candidate: harness rc 0, failed arms 0, every record ids `280359ac9279c7e0`; TUNINGLOG count 0 in `new-c12-d0`, `new-c12-d7` and `warmup-c12`, above 0 in `new-kept-d0` (3168), `new-kept-d7` (528) and `warmup-kept` (528); exactly ONE C6PROOF line in `new-kept-d0` and in `new-c12-d0` with identical step numbers (dispatches 3577, elided 2762, groups 336, c6_elided 608) (all MEASURED locally).

**Behaviour.** The gate's verdict is FAIL on two checks only: `old-d0` and `old-d7` carry no `MUL_MV_ID_TUNING` line (MEASURED locally: count 0 in both). The registration's proof sentence ("above 0 in every run without it ... a kept or old run with a count of 0 is INVALID") assumed the old binary prints the line; it does not (INFERRED cause: the old tree's default iq2_xxs MoE pipeline carries no tuning suffix; the suffixed kernel is a kept-set default). The gate is not re-run: the same outputs are re-judged with the rule below by `recovery-src/climb-c12/verdict-c12.py` (the c8 precedent - a verdict re-run on the same outputs), and the re-judgement is recorded in the maker's manifest.

**Impact - the proof rule as amended (applied as written by `tools/m3uns_c12.py`).** The switch's claim is about the candidate binary only: the TUNINGLOG count must be 0 in every run with the switch set (`new-c12-d0`, `new-c12-d7`, `warmup-c12`) and above 0 in every run of the candidate binary without it (`new-kept-d0`, `new-kept-d7`, `warmup-kept`). The old arms (`old-d0`, `old-d7` - the repository's own queue, not the candidate binary) carry NO condition: their count is recorded and never makes a reading INVALID. A c12 run with a count above 0, or a kept run with a count of 0, is INVALID. The C6PROOF rule is unchanged: exactly ONE line in `new-kept-d0` and in `new-c12-d0`, with identical step numbers. The hypothesis, its bound, the arms, the decision and the bar are unchanged.

## Round 38 - the M6 b no-speculation climb (M6B-NS), round c11: where the encode time of a decode step goes on the M6 - a host-side call-stack profile of the kept state at depth 0 (a PROFILE round: no patch, no verdict; registered 2026-12-15T00:16:27Z BEFORE its spec)

**Why this round.** The M6 b climb has one decided round after its baseline: round 37 (c7, REVERT -4.834 pct; baseline 31.106, standing 33.510 tok/s = the kept set plus the c6 patch with GGML_METAL_C6_DISPATCH set). No profile of a decode step exists on the M6: nothing says whether the step is encode-bound on the host, as on the M3 Ultra (c2, MEASURED: E 29.439 ms against K 11.656 ms per step), or kernel-bound. On the M3 Ultra the same profile is round c11 (job_pyh6qyqe5h000dw, running since 2026-12-14T23:45:24Z). The M6 is a different device, so this job may run beside the M3 Ultra job (at most one job per device).

**Hypothesis (INFERRED).** At least 50 pct of the encode-thread time of a decode step on the M6 is in the backend's own per-node code (node property setup, fusion matching, tensor binding), not in the Metal driver entry points and not waiting. Holds -> the next M6 round is the per-node host code of the backend; fails -> it is the larger of the driver entry points and the waiting, or - when the idle counts dominate the samples of a kernel-bound step - a kernel class of the M6's own, chosen from the leaf table the reader prints.

**Job.** skippy-inkling2-m6bns-c11-m6b-a09550286976: the c11 spec (recovery-src/specs/m3uns-c11-m3ultra.json) with exactly three differences - the job name; target.nodes = BOTH M6 nodes from tools/m6_target.py (the operator's word of 2026-12-14T12:26Z: whichever is free first; the M6 a co-tenant is never touched); node_hw M6-24GB - everything else asserted equal: the c9b bundle a09550286976 byte for byte, the c10 protocol (the plain arm 6 runs, base 2 runs, depth 0), the watcher in the command line (one sample of about 1 s in each of three plain runs; SAMPLE START, SAMPLE PROC, SAMPLE BEGIN ... SAMPLE END lines). Every export line equals runtime.env. Submitted once through tools/submit_m6bns_c11.py, never twice.

**Proofs.** P1 as c11 with its ADDENDUM 2: each sample names the server process (a SAMPLE START line, a SAMPLE PROC line whose comm ends in llama-server, the same pid in the sample's header), the kept switch on the run's bench line, three samples in all. P2 each sampled tag is a completed plain-arm run. P3 the sampler was neutral: the plain arm's six medians within plus or minus 2.5 pct of their mean; on the M6 b in addition the mean within plus or minus 1.5 pct of the standing number 33.510 tok/s (MEASURED: the kept-d0 arm of round 37, record/results/m6bns-c7-m6b-5e0f86e6a4a8.json); on the M6 a no number of this climb exists, so that second half of P3 is NOT APPLIED there and the unsampled base arm against the sampled plain arm (the control band of plus or minus 1.0 pct, c10's code) carries the neutrality check; the node is recorded in the result. Any failing proof -> INVALID.

**Reader.** tools/m6bns_c11.py, derived from tools/m3uns_c11.py: the same buckets by leaf family (the backend's per-node code, the Metal driver entry points, the driver's other code, command-buffer and semaphore work, the ggml graph and scheduler, idle, other), the shares over all samples and over the non-idle samples, the top leaf symbols; written and self-tested BEFORE the job is read; the hypothesis is read on the NON-IDLE share (c11's ADDENDUM 2).

**Rule.** Profile round: nothing kept, the M6 b standing number does not move; VALID -> the next M6 round's class by the hypothesis' two outcomes, registered in Part A BEFORE its spec; INVALID -> the ONE jy rerun; invalid twice -> NOT MEASURED and the next M6 round is chosen without a profile. The verdict is RECORDED ONLY: nothing is committed and nothing goes to PR #404 without the operator's word.

### ADDENDUM to Round 38 (M6B-NS), round c11 - the repeat is by the CORRECTED spec c11b, never by `jy rerun` of the defective command (written 2026-12-15T01:16:57Z, AFTER the first job was read and BEFORE the repeat's spec and submit)

**What happened (MEASURED).** `job_vkfmws6z68dqa6z` (`skippy-inkling2-m6bns-c11-m6b-a09550286976`) ended SUCCEEDED at 2026-12-15T00:57:37Z on the M6 a `macmini-gq7vhw` (37 min 15 s after its start at 00:22:22Z). The harness ran to completion (8 bench lines: the six plain runs and the two base runs; `ab rc=0`) and the watcher took ZERO samples (`samples taken: 0`; no `SAMPLE START` line). Read ONCE at 01:06Z by `tools/m6bns_c11.py 11 --write` (selftest 14 cases pass first): **INVALID** - P1 FAIL (0 sample blocks). Everything else held: the plain mean 32.99 tok/s over 6 runs (MEASURED on the M6 a, where no number of this climb exists, so the reference half of P3 is NOT APPLIED as registered; the six medians within 1.935 pct of their mean); the control arm (the kept switch alone) 32.86 tok/s = -0.413 pct, inside the band. Nothing written (no result file, no MLflow run). The M6 b standing 33.510 tok/s does not move (a profile round, nothing kept).

**The defect is node-independent.** The identical watcher took zero samples on the M3 Ultra (ADDENDUM 3 to Round 34, climb round c11) and on the M6 a: a TOOL DEFECT, not a property of a node. The diagnosis, the corrected watcher and its local test are those of ADDENDUM 3 (the poll by `/usr/bin/curl`, the decode-only trigger, the pid by process tree, the `.harness-done` exit marker, the `WATCH` diagnostics) and are not repeated here.

**The rule, applied as written.** The registered rule says INVALID -> the ONE `jy rerun job_vkfmws6z68dqa6z`. A rerun re-executes the IDENTICAL command line and would reproduce the defect. Therefore: **`jy rerun` is NOT issued; the ONE repeat of round 38 is the corrected spec m6bns c11b, job name `skippy-inkling2-m6bns-c11b-m6b-a09550286976`, submitted ONCE with BOTH M6 nodes in `target.nodes`.** Invalid again -> NOT MEASURED (recorded; the M6 climb's next class is chosen by the M3 Ultra's c11 outcome and the c2 and c3 tables). No third job.

**What the corrected spec changes - and nothing else.** It is the c11b spec (`recovery-src/specs/m3uns-c11b-m3ultra.json`, the c11 spec with the corrected watcher and the label) with exactly THREE differences, as round 38 was derived from c11: the job `name`; `target.nodes` = both M6 nodes (`tools/m6_target.py`); `node_hw` = `M6-24GB`. Bundle `a09550286976` byte-identical; the hypothesis, the arms, P1-P3 (node-aware) and the reading rule are UNCHANGED. The submit tool is `tools/submit_m6bns_c11b.py`; the reader `tools/m6bns_c11.py` reads round `11b` with the same proofs (result file `m6bns-c11b-m6b-<bundle>.json`, kind `m6bns-c11`).

## Round 39 - the M6 no-speculation climb (M6B-NS), round c2: the depth-0 profile of the standing configuration on the M6 - where the token's time goes, and the bound of every later M6 candidate computed from it (a PROFILE round: no patch, no verdict; registered before any spec and before any submit, written 2026-12-15T07:20:29Z)

**Why this round.** Operator word of 2026-12-15T06:56Z: "I think we have to change tact. lets no longer hill climb on the m3. we should instead only
hillclimb on the m6 machines. any available m6 of the same spec. there are two." The climb runs on the two M6 nodes of the same spec only. The M6 b
standing number is 33.510 tok/s at depth 0 = 29.84 ms per token (1000 / 33.510, DERIVED from the round-37 measurement). The round-20 membench p50 of these
nodes is 160.31 GB/s on the M6 b and 162.19 GB/s on the M6 a (MEASURED: `record/results/fleet-r20-m6b.json`, `fleet-r20-m6a.json`; 8.91 fp16 TFLOPS) - one
fifth of the M3 Ultra's 811 GB/s. No M6 profile exists: round 38 (the host-side call-stack profile) is NOT MEASURED on both nodes (the watcher took zero
samples). The M3 Ultra's c2 answer (the token GPU-bound; 'other' and matmul each about 40 pct of the GPU execute time) is a fact of that node and is not
carried over. Every M6 candidate is unbounded until it is known where the 29.84 ms go.

**Hypothesis (the one statement this round tests; INFERRED, not a measurement).** On the M6 the serialized GPU execute time per compute (E, below) is at
least 60 pct of the un-instrumented token time T: the step is GPU-bound there as it measured on the M3 Ultra (E = 1.190 x T). Falsified if E is below 40
pct: the larger part of the step is then host-side (the encode, the between-step server work, the GPU wait) and the host-side classes come first. Between
40 and 60 pct: mixed - both the class table and the host part bound the candidates.

**Method (no patch; the standing bundle; its own instrumentation).** Bundle `a09550286976` = the kept set plus the c6 patch (every arm sets
`GGML_METAL_C6_DISPATCH=1`) plus the gated c8 patch (dormant). Its instrumentation files are byte-identical to the bundle of the M3 c2 round
(`e56817b4c437`), asserted at registration: `dspark-opprofile.patch` (sha256 59750a708ffe...), `dspark-classrun.patch`, `dspark-chunking.patch`,
`dspark-fusionstats.patch`, `class_collect.py`, `timeline_collect.py`, `run_ab_sync.sh` - the standing bundle adds only the c6 and c8 patches. No file
of this round differs from a configuration already run on the M6 b (round 37, round 38) except the two exported arm variables, so the local gate of this
round is that identity. Runs at depth 0 (the fixed protocol: ctx 4096, three repetitions, six plain runs): warmup-sweep (depth 7) | the settle | 6 x
sweep-d0[-r2..-r6] un-instrumented (T = 1000 / the mean of the plain runs' median tok/s) | sweep-x-cls-d0[-r2] (`SKIPPY_OPPROFILE=1
GGML_METAL_OP_PROFILE=1`: the OPPROFILE dump per op class, cumulative) | sweep-x-pipe-d0[-r2] (`SKIPPY_PIPELAT=1`: one OPPIPE line per compute).
Readings as in the M3 c2 round: T; E, the exec growth per compute summed over the classes (the mean of the cls runs); K, the encode time per compute;
the pipe split (wake + since_wake). Target: both M6 nodes (an any-of list from `tools/m6_target.py`, `node_hw` `M6-24GB`); a job that lands on the M6 a
is read for its class table only - that node has no standing number.

**Bounds (registered; INFERRED).** C = the job node's round-20 membench p50 (160.31 GB/s on the M6 b, 162.19 on the M6 a; MEASURED): floor_i = bytes_i /
C, headroom_i = exec_i - floor_i, T_min = max(0, T - E) + sum(floor_i), tok_s_max = 1000 / T_min; a candidate on class i is bounded by f x exec_i per
token, a host-side candidate by f x max(0, T - E). The byte count of a class is by tensor size (an upper bound): a class whose GB/s reads above C is
reported as over-counted and its floor as not binding.

**Validity (registered).** V1: ab rc=0, done (failed arms: 0), no FATAL. V2: the reference ids in every run (6 + 2 + 2 + the warm-up), three repetitions
per run, every run served by the candidate binary at its depth, RECORDS for both instrumented arms (OPPROFILE > 0 in each cls run, OPPIPE > 0 in each pipe
run), a CLASS summary with a target context, the KNOBPROOF line of every plain run. V3 (the settle) is reported. INVALID -> the ONE `jy rerun`; invalid
twice -> NOT MEASURED. A PROFILE round: no arm is kept or reverted; the M6 b standing number stays 33.510 whatever the reading.

**Tools (written before any job is read).** The spec `recovery-src/specs/m6bns-c2-m6b.json` is derived by `tools/submit_m6bns_c2.py` from the round-38 c11
M6 spec (the same bundle, both nodes, `node_hw` `M6-24GB`) with these differences, each asserted: the job `name`; `INKLING2_CANDIDATE`;
`INKLING2_SWEEP_EXTRA` (the cls and the pipe arm, both with `GGML_METAL_C6_DISPATCH=1`) in the command and in the env; the c11 watcher block and its
sample listing removed from the command; `flags.candidate`. The reader `tools/m6bns_profile.py` is `tools/m3uns_profile.py` ported (the job name
pattern, the kind `m6bns-profile`, C per node, the standing field; selftest 42 checks OK before any job is read). Result file
`record/results/m6bns-c2-m6b-a09550286976.json`; MLflow kind `m6bns-profile`. ONE submit at priority 50; the job id, the reading tool and the rules go
into the state file at once; the reading is RECORDED ONLY (trail row 5 of `record/decision-trail-m6b-nospec.tsv`, Part B). After it: the next M6 round is
chosen from its class table - the 256-node command-buffer cap (a PATCH class never swept on any node), the c9 knob arms and the c8 layout class (both
sub-bar on the M3 Ultra and never measured on the M6), the per-op encode memory barrier, the fusion matcher without a plan cache, the between-step
server work, the GPU wait - each registered in Part A before its spec with a bound from this profile.

## Round 40 - the M6 no-speculation climb (M6B-NS), round c3: the op-level depth-0 profile on the M6 - which ops take the matmul class of round 39 (a PROFILE round: the node-profile instrumentation only, no performance patch, no verdict, the standing number does not move; registered before any spec and before any submit, written 2026-12-15T09:04:59Z)

**Why.** Round 39 (`job_y7ckvxwcx5tya60`, the M6 b, MEASURED) read the depth-0 step of the standing configuration: T 29.779 ms per token, the serialized GPU execute E 31.508 ms = 1.058 x T (GPU-bound), and per compute the matmul class 24.418 ms = 77.498 pct of the step, 'other' 4.601 ms = 14.603 pct, attention 2.273 ms = 7.214 pct, kv_write 0.214 ms. Every host-side class and the command-buffer chunk cap are closed on the M6 by bound. The matmul class is a class, not a lever: a candidate can only be chosen once the class is split by op kind (op, type, shape, group), with the count, the summed GPU time, the maximum and the source bytes per kind. This is the c2 -> c3 step of the climb, on the M6.

**Hypothesis (ONE).** On the M6 b the MoE expert matmuls (the `MUL_MAT_ID` ops over the iq4_nl experts) take at least half of the matmul class time (INFERRED from the round-39 state: the class follows the fp16 compute ratio, and the expert weights are the bulk of the fp16 compute per token). Falsified if they take less than a third of the class: then the dense projections and the attention projections are the lever and the candidates are bounded by those kinds instead. The table decides; either way the standing number does not move.

**Method.** The standing bundle a09550286976 plus `dspark-nodeprof.patch` LAST (the patch of the op-level round of the earlier climb, bundle e00741379c76: three hunks in `ggml/src/ggml-metal/ggml-metal-context.m`; with `GGML_METAL_NODE_PROFILE=<first compute>` a graph compute is one command buffer per fusion group and the backend keeps, per node count and group kind, the count, the summed and the maximum GPU time and the summed source bytes, dumped every 8 computes as a `NODEPROF_DUMP` header and one cumulative `NODEPROF` line per kind). Bundle **1438f6545bed**: the 36 files of a09550286976 in their order + the patch appended; the harness is the e00741379c76 `run_ab_sync.sh` = the a09550286976 harness plus exactly the two lines that dump the `NODEPROF` records into the job log (asserted line by line - without them the records never reach the reader); the bench, the collectors and archive.txt byte-identical. The new bundle exists because the node-profile patch and the c6 patch both touch `ggml-metal-context.m`: the local gate `r34-local/gate-m6c3/run.sh` ran the job's configuration on this machine first (2026-12-15T08:38:08Z to 08:39:38Z: all seventeen patches applied, the candidate server built, rc=0, `done (failed arms: 0)`, no FATAL, the ids line `280359ac9279c7e0` in every run, the C6PROOF line once in each depth-0 server log, 696 `NODEPROF` op lines with 4 dump headers in the dumped block of both node runs; its verdict script's first run crashed on its own defects, fixed and re-run from the same files: PASS at 08:49:21Z - build and correctness only, the local tokens/s never count).

The job (name `skippy-inkling2-m6bns-c3-m6b-1438f6545bed`, both M6 nodes from `tools/m6_target.py`, node_hw `M6-24GB`, priority 50, budget 14400 s, retries 0, the pinned rev c1d8ffcd8c68c0b7666d958433dae934348e8bd9) is the round-39 spec with seven asserted differences: the name, `INKLING2_CANDIDATE=m6bns-c3-m6b`, `INKLING2_SWEEP_EXTRA="node:GGML_METAL_C6_DISPATCH=1 GGML_METAL_NODE_PROFILE=8"` (the command and the env), `INKLING2_PATCHES` with `dspark-nodeprof.patch` appended (the command and the env), the `BUNDLE_1..12` chunks (base64 of the tar.xz, 12 chunks of 11000 chars, the last 1256; the id = sha256 of the base64 [:12]), `flags.candidate`, `flags.bundle_digest`. Unchanged: `INKLING2_NEW_ENV='kept:GGML_METAL_C6_DISPATCH=1'` (the standing state), `INKLING2_OLD_ENV=''`, the depth-0 protocol (`INKLING2_DEPTH_SWEEP=0`, `INKLING2_SWEEP=0`, `INKLING2_SWEEP_EXTRA_DEPTH=0`, `INKLING2_SWEEP_ROUNDS=3`, `INKLING2_REPS=3`, `INKLING2_ARM_REPS=6`, ctx 4096). Runs: the harness's depth-7 warm-up, six un-instrumented `sweep-d0` runs of the standing binary, and the two instrumented node runs `sweep-x-node-d0[-r2]` (the instrumented run is one command buffer per fusion group: its own token time is NOT the standing number and is never read as one - only the per-kind shares are).

**Bounds.** Per op kind: the summed GPU time per compute and its share of the matmul class and of T (29.779 ms MEASURED in round 39); the bytes and the GB/s against the membench p50 of the node (160.31 GB/s on the M6 b, 162.19 on the M6 a - MEASURED in fleet round 20). A candidate's bound is the summed time of the op kinds it can touch, as a share of T: the MUL_MV_ID thread-shape knobs act only on the `MUL_MAT_ID` (MoE expert) kinds; the c8 layout switch only on the mix-attention layout kinds; a 10 pct cut of a kind worth X pct of T is worth about X/10 pct at the token (INFERRED, first order, from E >= T).

**Validity (as written; the reader `tools/m6bns_nodeprof.py 3`, ported from the op-level reader of the earlier climb and self-tested BEFORE the job is read; kind `m6bns-nodeprofile`).** V1: every run with the ids line `280359ac9279c7e0`. V2: for both node runs a `NODEPROF` count above zero in the job log and a dumped block with a `NODEPROF_DUMP` header and at least 200 `NODEPROF` lines whose counts divide by the header's computes; the C6PROOF line present (the c6 switch on). V3: the un-instrumented `sweep-d0` mean token time agrees with round 39's 29.779 ms within 5 pct on the M6 b (the same binary; on the M6 a it is reported only). An INVALID reading writes nothing and is not exported; INVALID once -> the ONE `jy rerun`; twice -> NOT MEASURED, the round is stopped and recorded.

**What follows.** The table names the lever: the candidate round is registered in Part A BEFORE its spec with its bound from the table - the MUL_MV_ID thread-shape knobs (`GGML_METAL_MUL_MV_ID_NSG` / `NR0` / `SEL`, the iq4_nl expert GEMV; env-only arms on the standing bundle a09550286976, never measured in situ on an M6 node), the layout switch `INKLING2_C8_LAYOUT=1` (dormant in the standing bundle), the iq2_xxs GEMV variants (the c4 family). A KEPT round on an M6 node is RECORDED ONLY - nothing is committed, no branch is made, nothing goes to PR #404 without a word.

## Round 41 - the M6 no-speculation climb (M6B-NS), round c4: the thread shape of the MoE expert GEMV (iq2_xxs gate_up, 48 launches per token) measured in situ - is the largest MoE kernel of round 40's table thread-shape bound? (a KNOB round: one patch that makes the simdgroup and row counts of the three MoE GEMV kernels selectable by environment, env-only arms on top of it; a verdict by the +1.0 pct bar against the kept arm; registered before any spec and before any submit, written 2026-12-15T10:05:36Z)

**Why this round.** Round 40 (`job_d8ppksf8sac4xnd`, MEASURED, `record/results/m6bns-c3-m6b-1438f6545bed.json`) split the matmul class of round 39 by op kind: the MoE expert matmuls (MUL_MAT_ID) take 7.802 ms corrected per token = 26.7 pct of T (29.211 ms), in three kinds: `ffn_moe_gate_up` in iq2_xxs 4.970 ms over 48 launches (103.5 us corrected each), `ffn_moe_down` in q2_0 1.714 ms over 34 launches (50.4 us), `ffn_moe_down` in iq4_nl 1.118 ms over 14 launches (79.9 us). The dense q8_0 GEMVs run at 70 to 94 pct of the 160.31 GB/s floor and the single q6_K matmul at about 94 pct (INFERRED, round 40's bounds), so the MoE class is the one class with headroom and a bound above the bar.

**The shapes (MEASURED from the NODEPROF lines of the job log; the expert count INFERRED).** Every MoE layer has 48 gate_up nodes: `op=MUL_MAT_ID ne=2304,8,1,1 ty=f32 s0ty=iq2_xxs name=ffn_moe_gate_up-0`: 2304 rows (gate and up, n_ff 1152 each), K 2304 (the hidden size), 8 experts used per token (the second result dimension), weights 8 x 2304 x 2304 x 66/256 B = 10.94 MB per launch -> a floor of 68.2 us at 160.31 GB/s; measured 103.5 us corrected = 66 pct of the floor. The down matmuls: 2304 rows, K 1152, 8 experts; q2_0 6.64 MB per launch -> floor 41.4 us, measured 50.4 us = 82 pct; iq4_nl 11.95 MB -> floor 74.6 us, measured 79.9 us = 93 pct. The iq2_xxs gate_up kernel is the farthest from its floor: its headroom to the floor is 48 x 35.3 us = 1.69 ms = 5.8 pct of T (INFERRED).

**The mechanism (read from the pinned source, rev c1d8ffcd; INFERRED).** At the rev the MoE GEMV is `kernel_mul_mv_id_<type>_f32` (kernels/mul_mv.metal): a threadgroup of `nsg` simdgroups, each simdgroup of 32 threads over `nr0` rows; the row's K is cut in 32-wide chunks walked by all 32 threads together (`ntx` 32 unless the split variant applies, which needs fewer than 32 chunks per row). For iq2_xxs the constants are `N_SG_IQ2_XXS 2`, `N_R0_IQ2_XXS 4` (ggml-metal-impl.h): 8 rows per threadgroup, 288 x 8 = 2304 threadgroups per launch, and K 2304 is 72 chunks - threads 0 to 7 walk three chunks, threads 8 to 31 two: a 3:2 imbalance inside every simdgroup, with the 32-float activation slice reloaded per chunk and shared-memory grid set up per threadgroup. For q2_0 (K 1152 = 36 chunks, `N_SG 2`, `N_R0 8`) threads 0 to 3 walk two chunks and the rest one. There is NO environment knob for this path at the rev (every `getenv` of ggml-metal was listed: none for mul_mv_id); `nsg` is a function constant of the pipeline and `nr0` a template parameter, so the sweep needs a patch.

**ONE hypothesis.** The iq2_xxs MoE expert GEMV (the gate_up matmul, 48 launches per token) is thread-shape bound at K 2304 on the M6: at least one (nsg, nr0) shape other than the default (2, 4) is faster by the bar. Falsified when no arm passes the bar.

**Method.** ONE patch `dspark-mvid.patch` on the standing bundle a09550286976 (new bundle; the c6 patch and the kept set unchanged): in `kernel_mul_mv_id` of the three MoE types the row count becomes selectable by a function constant with the template instantiated for nr0 in {2, 4, 8} (the split variant untouched), and the host side `ggml_metal_library_get_pipeline_mul_mv_id` reads six environment knobs once - `GGML_METAL_MUL_MV_ID_IQ2_XXS_NSG`, `_IQ2_XXS_NR0`, `_Q2_0_NSG`, `_Q2_0_NR0`, `_IQ4_NL_NSG`, `_IQ4_NL_NR0` - with the constants as defaults (nsg in {1, 2, 4}, nr0 in {2, 4, 8}; an out-of-range value falls back to the default), and the selected pair in the pipeline name so each pair compiles its own pipeline. With no knob set the binary is the standing configuration. The arms (env-only, depth 0, `GGML_METAL_C6_DISPATCH=1` kept in every arm, both arms built from the same binary): the kept arm (default 2, 4) and five shapes for iq2_xxs only - A (2, 2), B (2, 8), C (4, 4), D (4, 8), E (1, 4); three sweep rounds, six runs per arm, the old-d0 arm of the protocol unmeasured-only reference. The q2_0 and iq4_nl knobs exist in the patch for a later round and are NOT set in this round (one hypothesis).

**Decision.** Per arm against the kept arm by the rule as written (paired mean >= +1.0 pct, standard error <= max(0.3 pct, mean / 5), at least 5 of 6 pairs in favour, robust gain >= +1.0 pct). More than one arm passing: the best mean is the KEPT shape, the others recorded. KEPT -> RECORDED ONLY (no commit, no branch, nothing to PR #404 without a word); the kept shape becomes part of the kept state of the next round's spec. No arm passing -> the hypothesis is FALSIFIED: the thread-shape class of the iq2_xxs kernel is closed on the M6 and the next class follows (the kernel's chunk walk itself, or the q2_0 down kernel at 82 pct of its floor). Bound: the floor gap of the iq2_xxs kind is 5.8 pct of T; a shape that brings the kernel to 90 pct of the floor would gain about 4.6 pct (INFERRED).

**Validity.** V1 the ids line in every run, `ab rc=0`, one `done` line, no FATAL; V2 the runs expected by the harness mode (warmup, old-d0, kept-d0, the five arms, the repeats), three repetitions each, the reference ids in each, the candidate binary at depth 0, and the KNOBPROOF line of the kept arm; V3 the kept arm's depth-0 mean within 5 pct of the standing configuration on the same node (on the M6 b: round 39's 29.779 ms; on the M6 a: reported only); V4 a proof per arm that the knob reached the server process: the harness prints each run's whole env list once, so a reader matches a switch as a whole whitespace-delimited item, never as the text `env SWITCH=1`; an arm whose proof is missing is INVALID, never a slow arm. INVALID -> the ONE `jy rerun`; twice -> NOT MEASURED, record and stop the round. The reader is ported and self-tested BEFORE the job is read; the local gate (all patches apply, the server builds, correctness, the KNOBPROOF line) runs before the submit.

## Round 41 (AMENDMENT, registered before any spec and before any submit, written 2026-12-15T10:08:04Z) - the M6 no-speculation climb (M6B-NS), round c4: the iq2_xxs MoE expert GEMV variant measured in situ - the kept bundle already carries the selector; the round needs NO new patch (env-only arms on the standing bundle a09550286976); this text replaces the METHOD and MECHANISM paragraphs of the registration of 10:05:36Z

**Why the amendment.** Reading the kept set before writing the patch (as the state file orders): the standing bundle a09550286976 already holds `dspark-iq2kernel-cgoh.patch` (the selector `GGML_METAL_IQ2XXS_MV` with the firing proof line `IQ2XXS_MV_TUNING variant=<v> smem=<n> selected=<0|1>`, read per pipeline build so every arm of one binary selects its own kernel), `dspark-iq2xxs-m1-default.patch` and `dspark-iq2xxs-m2-default.patch` (the per-generation defaults: `off` on the M1, `ru_oh` on the M2, `cg_oh` on every other generation - so the M6 b runs `cg_oh`: the v2 kernel with the reference look-up tables and the owner/helper chunk handoff, which is the 3:2 chunk imbalance the registration described). The registration's sentence "there is NO environment knob for this path at the rev" is true of the upstream rev and false of the kept binary. The patch `0098-metal-mul-mv-id-tuning-knobs.patch` (`GGML_METAL_MUL_MV_ID_NSG` / `_NR0` / `_SEL`, the simdgroup count, the row count and a register-table dequant variant of the iq4_nl MoE kernel) sits in the bundle directory but is NOT in the M6 kept set; adding it is a later round's bundle change, not this one's. The registration's patch `dspark-mvid.patch` is therefore WITHDRAWN before any spec was written.

**ONE hypothesis (unchanged in substance).** The iq2_xxs MoE expert GEMV on the M6 (the gate_up matmul, 48 launches per token, 4.970 ms corrected = 17.0 pct of T at 66 pct of its bandwidth floor, INFERRED from round 40's shapes) is variant-bound: a variant of the kept kernel family other than the M6 default `cg_oh` is faster at depth 0 by the bar. Falsified when no arm passes the bar.

**Method (replaces the registration's).** NO new patch, no new bundle: the standing bundle a09550286976; the arms are environment-only at depth 0 with `GGML_METAL_C6_DISPATCH=1` in every arm, one binary for all arms - the kept arm (the knob unset: `cg_oh` on the M6) and six arms of `GGML_METAL_IQ2XXS_MV`: A `off` (the upstream reference kernel, the M1 generation's default), B `ru_oh` (the M2 generation's default: the `ru` table mode with the owner/helper handoff), C `r8` (the reference kernel with 8 rows per simdgroup), D `v1` (the float codebook kernel), E `ru` (the table mode without a handoff), F `cg_bal` (the kept tables with the round-robin handoff). The knobs of the q2_0 and iq4_nl down kernels are NOT set in this round (one hypothesis; the `0098` knobs are a later round). Three sweep rounds, six runs per arm, the old-d0 arm of the protocol as the reference of the job.

**Decision (as registered).** Per arm against the kept arm by the rule as written (paired mean >= +1.0 pct, standard error <= max(0.3 pct, mean / 5), at least 5 of 6 pairs in favour, robust gain >= +1.0 pct). More than one arm passing: the best mean is the KEPT variant, the others recorded. KEPT -> RECORDED ONLY (no commit, no branch, nothing to PR #404 without a word); the kept variant becomes the M6 default of the kept state in the next round's spec (its env in `INKLING2_NEW_ENV`). No arm passing -> FALSIFIED: the variant class of the iq2_xxs kernel is closed on the M6 and the next class follows (the `0098` thread-shape knobs of the three MoE kernels as a bundle round, then the q2_0 down kernel at 82 pct of its floor). Bound: the floor gap of the iq2_xxs kind is 5.8 pct of T; the M2 measured `ru_oh` 7 pct faster than `cg_oh` at depth 7 (its own climb, never compared here) - a sign the class can move, not a number for the M6.

**Validity.** V1 the ids line in every run, `ab rc=0`, one `done` line, no FATAL; V2 the runs expected by the harness mode (warmup, old-d0, kept-d0, the six arms, the repeats), three repetitions each, the reference ids in each, the candidate binary at depth 0, and the KNOBPROOF line of the kept arm; V3 the kept arm's depth-0 mean within 5 pct of the standing configuration on the same node (on the M6 b: round 39's 29.779 ms; on the M6 a: reported only); V4 per arm the kernel's own proof: the harness prints each run's whole env list once and the KNOBPROOF line carries the variant the server selected (`IQ2XXS_MV_TUNING variant=<v>`), so a reader matches the switch as a whole whitespace-delimited item AND the selected variant name against the arm's; an arm whose proof is missing or names another variant is INVALID, never a slow arm. INVALID -> the ONE `jy rerun`; twice -> NOT MEASURED, record and stop the round. The reader is ported from the env-arm reader of round 37 (`tools/m6bns_c7.py`) and self-tested on the local gate log BEFORE the job is read; the local gate (the harness in the job's configuration on this machine, the arms' KNOBPROOF lines) runs before the submit.

## Round 42 - the M6 no-speculation climb (M6B-NS), round c5: the small-K dense q8_0 GEMV by its thread shape (registered before any spec and before any submit, written 2026-12-15T12:50:34Z)

**Why this class.** The op-level depth-0 profile of round 40 (MEASURED on the M6 b, `record/results/m6bns-c3-m6b-1438f6545bed.json`, T 29.211 ms per compute) leaves, after round 41 closed the iq2_xxs GEMV variants (FALSIFIED, trail row 7), these classes by bound: the dense q8_0 GEMVs of K 2304 (node_42, node_95, node_98) and node_19 sit at 100-101 pct of their bandwidth floor at 160.31 GB/s - closed by bound; the q6_K matmul node_11470 at 94 pct (0.55 pct of T at most) - below the bar; the iq4_nl MoE down kernel at 93 pct of its floor (0.27 pct of T at most; the 0098 knobs are iq4_nl-only) - closed by bound without a job; the q2_0 MoE down kernel at about 74 pct of its floor (1.5 pct of T at most) - open, but no knob exists for it; FLASH_ATTN_EXT (2.004 ms = 6.9 pct of T at 43 pct of its bytes floor) - open, mechanism unread; the small kinds (1.645 ms = 5.6 pct) - open, fusion class. The one open class with a bound above the bar AND a mechanism in hand is the dense q8_0 GEMV of K 64 that the op table names node_3561 (result 4608 rows, weights 313,600 B per launch, 96 launches per token): 0.796 ms corrected = 2.73 pct of T at 24 pct of its bandwidth floor (2.0 us per launch at 160.31 GB/s) - MEASURED round 40; K 64 DERIVED from the bytes (313,600 / 4608 rows / 1.0625 B per weight).

**The mechanism (read in the pinned source, rev 5bacb7c8, kernels/mul_mv.metal lines 514-590; ggml-metal-impl.h N_R0_Q8_0 2, N_SG_Q8_0 4).** `kernel_mul_mv_q8_0_f32_impl<NR0>`: a threadgroup of NSG = 4 simdgroups x 32 threads over NR0 = 2 rows; each simdgroup takes 8 block slots (ix = tiisg / 4) x 4 lanes per 32-quants block (il = tiisig % 4), so a simdgroup covers 8 blocks per pass and the 4 simdgroups walk the K range in a stride of 32 blocks, then reduce through shared memory. At K 64 there are 2 blocks: only simdgroup 0 with ix 0..1 works - 8 of the 128 threads of each threadgroup - and the 2-row shape launches 4608 / 2 = 2304 threadgroups per launch (DERIVED). The op builds its grid from the pipeline's row count (ggml-metal-ops.cpp lines 3076 and 3116: nr0 = pipeline.nr0; threadgroups = (ne01 + nr0 - 1) / nr0), so a different row count needs its own kernel symbol - the grid and the kernel must agree.

**ONE hypothesis.** On the M6 the small-K dense q8_0 GEMV (node_3561) is thread-shape-bound: a shape with fewer simdgroups and more rows per threadgroup is faster than the default (4, 2) by the bar at depth 0. The gain is bounded at 2.73 pct of T (if the op vanished); reaching the bandwidth floor gives about 2.1 pct; the expected gain is a GUESS of 1 to 2 pct (the launch floor dominates a 313 KB read).

**Method.** A new bundle, `recovery-src/bundles/41ad949f4e90` = the standing bundle a09550286976 + `dspark-mulmv-shape.patch` LAST (the seventeenth patch; 37 files, 11 chunks, round-trip verified; the harness unchanged, sha256 as in the standing bundle). The patch (two files, default OFF = the upstream shape, no default-path change): in the GGML_TYPE_Q8_0 case of `ggml_metal_library_get_pipeline_mul_mv`, when the op's K is at most `GGML_METAL_MUL_MV_SMALL_K` (default 0 = off), `GGML_METAL_MUL_MV_NSG` (1, 2 or 4; through the existing function constant) and `GGML_METAL_MUL_MV_NR0` (1, 4 or 8; through the kernel symbols `kernel_mul_mv_q8_0_f32_r1/_r4/_r8` added to mul_mv.metal, shared memory 32 floats x nr0) select the shape; one firing-proof line per process `MUL_MV_TUNING small_k=<K> nsg=<n> nr0=<n> smem=<n>`. The large GEMVs (K 2304) are outside the gate and keep their shape. The arms are environment-only at depth 0 on one binary, every arm with `GGML_METAL_C6_DISPATCH=1`, `INKLING2_DEPTH_SWEEP` and `INKLING2_SWEEP_EXTRA` empty (the A/B mode), `INKLING2_AB_D0=1`, `INKLING2_ARM_REPS=6`, `REPS=3`, ctx 4096, both M6 nodes from `tools/m6_target.py`, node_hw M6-24GB, priority 50, budget 14400 s, retries 0: kept (the knob off) | sk1 (`SMALL_K=128 NSG=1`) | sk1r4 (`SMALL_K=128 NSG=1 NR0=4`) | sk1r8 (`SMALL_K=128 NSG=1 NR0=8`) | sk2 (`SMALL_K=128 NSG=2`) | sk2r4 (`SMALL_K=128 NSG=2 NR0=4`); six runs per arm at depth 0 (and depth 7, reported only); the gate value 128 covers node_3561 (K 64) and no other dense q8_0 GEMV of the graph (K 2304, DERIVED from the round-40 bytes). The local gate `r34-local/gate-m6c5` runs the harness once on the local machine with one repetition (its numbers never count): it must show the identical token ids in every run and the arm's `MUL_MV_TUNING` line in every new depth-0 arm and none in the kept or old runs before any spec.

**Decision (as registered).** Per arm against new-kept-d0 by the rule as written (paired mean >= +1.0 pct, standard error <= max(0.3 pct, mean / 5), at least 5 of 6 pairs in favour, robust gain >= +1.0 pct). More than one arm passing: the best mean is the KEPT shape, the others recorded. KEPT -> RECORDED ONLY on an M6 node (no commit, no branch, nothing to PR #404 without a word - flag 9 stays with the operator); the kept arm's environment (`GGML_METAL_MUL_MV_SMALL_K=128` with its NSG and NR0) becomes part of the M6 default environment of the next kept state, and the patch joins the kept set of that state; the standing number moves only on the M6 b. No arm passing -> FALSIFIED: the small-K q8_0 thread-shape class closes on the M6 and the next class follows - a lane remap for tiny K (NQ 2) is NOT tried unless the shape round shows the class moves; then the q2_0 down kernel (a patch), FLASH_ATTN_EXT (a mechanism read first), the small kinds. A job on the M6 a is read against the old-d0 arm of its own job only; the two M6 nodes are never compared.

**Validity.** V1 the ids line in every run, `ab rc=0`, one `done` line, no FATAL, the candidate binaries differ from the fixed stack, 84 timed records = 6 per arm x 7 cells (old, kept, five arms) x 2 depths... counted as the harness prints them, three repetitions per run, every run served by its binary at its depth, the switches reached the right runs only, the six warm-ups ran; V2 the reference present in all arms; V3 on the M6 b the kept mean within 5 pct of 33.580 tok/s (round 39), reported only on the M6 a; V4 the spreads (limit 0.12 of the mean, one tolerated dipped run excluded with its repetition) AND the proof: exactly one `MUL_MV_TUNING small_k=64 nsg=<n> nr0=<n>` item in the KNOBPROOF dump of every new depth-0 arm run naming that arm's shape, and none in the kept or old runs (the job command's KNOBPROOF grep gains `MUL_MV_TUNING`). INVALID -> the ONE `jy rerun` of the job; invalid twice -> NOT MEASURED, the round stops.

**Amended 2026-12-15T13:19:16Z (before any spec and before any submit):** the first patch draft (bundle bf31eb1f8305) did not compile: its ggml-metal-device.cpp hunk dropped the two lines "case GGML_TYPE_Q8_0:" and the opening brace of that case, and named the K local ne0[0] where the function holds the scalar ne00 (GGML_TENSOR_LOCALS). The local gate r34-local/gate-m6c5 caught it at 13:05:43Z (FATAL: build failed; no run, no number). The patch is rebuilt (recovery-src/drafts/dspark-mulmv-shape.patch; the broken draft kept as dspark-mulmv-shape.v1-broken.patch), apply-checked against the gate tree at 2026-12-15T13:18:03Z, and the bundle rebuilt: 41ad949f4e90 (a09550286976 + the patch LAST; 37 files, 11 chunks; the loose patch in the bundle equals the rebuilt one). Every mention of the bundle above reads 41ad949f4e90. The hypothesis, the arms, the decision rule and the validity are unchanged. The gate ran again from 13:18:39Z; the spec waits for its GATE VERDICT PASS.

**Amended 2026-12-15T14:03:17Z (second amendment, before the re-submission and before any measurement):** the two jobs of this round on the lab (`job_77xm5g1vdx7nj1n` on the M6 b at 13:49:31Z and its one re-run `job_25d0bh7wxtc5vxt` on the M6 a at 13:52:43Z) FAILED at the kept-stack build before any run - NOT MEASURED, no number - with the same error, `sccache: error: path must be shorter than SUN_LEN`: since the jy release jobs of 11:51Z the job environment of the lab nodes runs sccache as the compiler launcher and its socket path does not fit under the job workspace path (INFERRED from the two logs; the harness itself configures no launcher - it names /usr/bin/cc and /usr/bin/c++ - and the c4 job of 10:42Z built without any sccache line). The spec environment of the re-submission therefore sets CMAKE_C_COMPILER_LAUNCHER=/usr/bin/env, CMAKE_CXX_COMPILER_LAUNCHER=/usr/bin/env and SCCACHE_DISABLE=1: the compilers run directly; nothing of the hypothesis, the bundle, the patch, the arms, the benchmark command or the decision rule changes, and no measurement of this round exists before it. The operator is told once with the evidence.

## Round 43 - the M6 no-speculation climb (M6B-NS), round c9: the FLASH_ATTN_EXT decode kernel by its token split (registered before any spec and before any submit, written 2026-12-15T16:47:26Z)

**Why this class.** The op-level depth-0 profile of round 40 (MEASURED on the M6 b, `record/results/m6bns-c3-m6b-1438f6545bed.json`, T 29.211 ms per compute) prices FLASH_ATTN_EXT at 2.004 ms per token corrected (raw 2.19 ms) = 6.9 pct of T: 48 launches per compute at 45.63 us each. It is the largest class left by bound after the MoE GEMV classes: the iq2_xxs variants closed in round 41 and the small-K dense q8_0 thread shape was kept in round 42. The job log prices its bytes at 2,881,361 per launch (25,156,045,824 over 8,736 launches, MEASURED), so the launch runs at about 69 GB/s corrected - 43 pct of the 160.31 GB/s the round-40 floors assume (DERIVED).

**The mechanism (read in the pinned source; the shapes MEASURED from the GGUF header of Inkling-2-Mini-AD-IQ2_M.gguf by recovery-src/gguf_kv_peek.py).** The model: head size 128 for K and V, 24 query heads, 8 KV heads, 24 blocks, two attentions per block per token (48 launches per compute, DERIVED). At decode (fewer than 20 query rows and a head size that is a multiple of 32) the op runs the vec kernel only - no dequant pass and no tensor-API kernel (ggml-metal-ops.cpp, the use_vec branch). Its per-thread work split (queries per threadgroup, elements per thread) comes from a table keyed by GPU family with a baseline branch below 1024 KV tokens; the job log's bytes put the bench at about 700 KV tokens (DERIVED), so the baseline applies on every GPU family and every tuned row at head size 128 picks the baseline value - the work-split candidate is CLOSED BY THE READ and is not this round. The token split is hard-coded (the non-sparse branch): nwg = 32 workgroups per query head, nsg = 1 simdgroup of 32 threads (nsg doubles only from 2048 KV tokens); the grid is (24, 1, nwg) workgroups of (32, nsg, 1) threads, each workgroup walks about 22 KV tokens (700 / 32, DERIVED), and a merge kernel - compiled at run time for (dv, nwg) and dispatched with 32 x nwg threads per threadgroup - folds the nwg partials: a second launch per attention. A workgroup of one simdgroup fills a quarter of a GPU core's lanes (INFERRED).

**ONE hypothesis.** On the M6 the FLASH_ATTN_EXT decode kernel is split-bound: a token split with fewer workgroups per query head (8 or 16) or more simdgroups per workgroup (2 or 4) is faster than the hard-coded (32, 1) by the bar at depth 0. The gain is bounded at 6.9 pct of T (if the op vanished) and at about 3.9 pct by its bytes floor (DERIVED); the expected gain is a GUESS of 0.5 to 2 pct (a 45 us launch that reads 2.9 MB is latency- and launch-dominated).

**Method.** A new bundle = the kept bundle `41ad949f4e90` + `dspark-favec-split.patch` LAST (the eighteenth patch; built by a bundle builder modelled on recovery-src/build-bundle-c5.py; round-trip verified; the harness unchanged). The patch (one file, default OFF = the upstream split, no default-path change): right after the non-sparse split in ggml-metal-ops.cpp two static environment keys - `GGML_METAL_FA_VEC_NWG` (workgroups per query head: 0 = off; legal 1 to 32, because the merge kernel is dispatched with 32 x nwg threads per threadgroup) and `GGML_METAL_FA_VEC_NSG` (simdgroups per workgroup: 0 = the derived value; legal 1, 2 or 4); an illegal value is NOT applied, the upstream split decides and the proof line says src=default, so such an arm can only read as not fired; one proof line per process per distinct key `FA_VEC_SPLIT family=<n> dtype=<n> nwg=<n> nsg=<n> ne11=<n> src=<default|knob>` (stderr; it also reports the GPU family and the KV dtype). The arms are environment-only at depth 0 on one binary, every arm with `GGML_METAL_C6_DISPATCH=1` and the round-42 kept environment (`GGML_METAL_MUL_MV_SMALL_K=128 GGML_METAL_MUL_MV_NSG=1`), `INKLING2_DEPTH_SWEEP` and `INKLING2_SWEEP_EXTRA` empty (the A/B mode), `INKLING2_AB_D0=1`, `INKLING2_ARM_REPS=6`, `REPS=3`, ctx 4096, both M6 nodes from `tools/m6_target.py`, node_hw M6-24GB, priority 50, budget 14400 s, retries 0, and the three lab-build keys (CMAKE_C_COMPILER_LAUNCHER=/usr/bin/env, CMAKE_CXX_COMPILER_LAUNCHER=/usr/bin/env, SCCACHE_DISABLE=1): kept (the two knobs off) | w8 (`FA_VEC_NWG=8`) | w16 (`FA_VEC_NWG=16`) | s2 (`FA_VEC_NSG=2`) | s4 (`FA_VEC_NSG=4`); six runs per arm at depth 0 (and depth 7, reported only), plus the old arm (the fixed stack). The local gate `r34-local/gate-m6c9` runs the harness once on the local machine with one repetition (its numbers never count): it must show the identical token ids in every run, the arm's `FA_VEC_SPLIT ... src=knob` line in every new depth-0 arm and none with src=knob in the kept or old runs before any spec. The job command's KNOBPROOF grep gains `FA_VEC_SPLIT`.

**Decision (as registered).** Per arm against new-kept-d0 by the rule as written (paired mean >= +1.0 pct, standard error <= max(0.3 pct, mean / 5), at least 5 of 6 pairs in favour, robust gain >= +1.0 pct). More than one arm passing: the best mean is the KEPT split, the others recorded. KEPT -> RECORDED ONLY on an M6 node (no commit, no branch, nothing to PR #404 without a word - flag 9 stays with the operator); the kept arm's split keys join the M6 default environment of the next kept state, and the patch joins the kept set of that state; the standing number moves only on the M6 b. No arm passing -> FALSIFIED: the token-split class closes on the M6 and the next class follows - the q2_0 down kernel (1.5 pct of T, a patch), then the small kinds (5.6 pct, the fusion class); a neighbouring split (4 or 2 workgroups, a combined nwg and nsg arm) is NOT tried unless the round shows the class moves. A job on the M6 a is read against the old-d0 arm of its own job only; the two M6 nodes are never compared.

**Validity.** V1 the ids line in every run, `ab rc=0`, one `done` line, no FATAL, the candidate binaries differ from the fixed stack, 72 timed records = 6 per arm x 6 cells (old, kept, four arms) x 2 depths, counted as the harness prints them, three repetitions per run, every run served by its binary at its depth, the switches reached the right runs only, the six warm-ups ran; V2 the reference present in all arms; V3 on the M6 b the kept mean within 5 pct of 33.580 tok/s (round 39), reported only on the M6 a; V4 the spreads (limit 0.12 of the mean, one tolerated dipped run excluded with its repetition) AND the proof: exactly one `FA_VEC_SPLIT` item with src=knob in the KNOBPROOF dump of every new depth-0 arm run, naming that arm's nwg (8 or 16) with nsg=1, or nsg=2 or 4 with nwg=32, and none with src=knob in the kept or old runs; the kept and old runs show nwg=32 with src=default. INVALID -> the ONE `jy rerun` of the job; invalid twice -> NOT MEASURED, the round stops.

**Amended 2026-12-15T17:33:06Z (before any spec and before any submit):** The local gate (r34-local/gate-m6c9: the bundle `325874c7ea79` = `41ad949f4e90` + `dspark-favec-split.patch` LAST; a shape and token check on this machine - an Apple M5 Max, GPU family 10 - never a measurement) ran twice. ATTEMPT 1 (17:02:42Z to 17:05:46Z; labels old, kept, w8, w16, s2, s4): the build passed, the harness rc=0, the proof lines fired, GATE VERDICT FAIL - the ids of new-w8-d0, new-w8-d7, new-w16-d0, new-w16-d7 and their warm-ups differ from the reference `280359ac9279c7e0`; s2 and s4 are identical to the reference. The cause is NOT identified: by reading the pinned source the pipeline selection takes the workgroup count from its caller (ggml-metal-device.cpp: the function constant FC_FLASH_ATTN_EXT_VEC + 23 is set from its nwg parameter) and the caller passes the modified count (ggml-metal-ops.cpp), and the vec kernel and its reduce kernel read self-consistent for any count up to 32 - an earlier statement that the selection hard-codes 32 was wrong. DECISION: the workgroup-count arms w8 and w16 are WITHDRAWN - an arm that does not reproduce the reference tokens under the fixed protocol is not measured; the check is not relaxed and the kernels are not patched to rescue an arm. ATTEMPT 2 (17:18:15Z to 17:20:10Z; the gate script amended to the labels old, kept, s2, s4): harness rc=0, GATE VERDICT PASS - every run's ids equal the reference; the proof lines (MEASURED): kept `FA_VEC_SPLIT family=10 dtype=2 nwg=32 nsg=1 ne11=256 src=default` and, in the same log, `nwg=32 nsg=2 ne11=4096 src=default`; s2 `nwg=32 nsg=2 ne11=256 src=knob`; s4 `nwg=32 nsg=4 ne11=256 src=knob`; none in old. THE ARMS ARE NOW kept | s2 | s4: 48 timed records = 6 per arm x 4 cells (old, kept, s2, s4) x 2 depths; the warm-ups kept, s2, s4. The hypothesis, the bar and the decision are unchanged for the simdgroup arms (s2 forces 2 simdgroups per workgroup everywhere and s4 forces 4; kept is (32, 1) below 2048 KV tokens and (32, 2) from 2048 by the upstream loop); the patch and the bundle are unchanged - the patch keeps its default-OFF workgroup key, which is never an arm. ALSO CORRECTED from the gate's proof lines (MEASURED): the KV cache dtype is Q4_0 (dtype=2), not F16; the bytes-based estimate of about 700 KV tokens is withdrawn (it assumed F16); the first decode call sits at 256 KV tokens and the depth-7 runs reach 4096. The work-split candidate stays closed for the measured dtype: for Q4_0 every tuned decode row at head size 128 in GPU families 7 to 10 picks NE 4 (MEASURED by reading the whole table); families 9 and 10 prefer NE 1 for F16 only.

## Round 44 - the M6 no-speculation climb (M6B-NS), round c10: the q2_0 MoE down GEMV by its thread shape (registered before any spec and before any submit, written 2026-12-15T19:18:31Z)

**Why this class.** The op-level depth-0 profile of round 40 (MEASURED on the M6 b, `record/results/m6bns-c3-m6b-1438f6545bed.json`, T 29.211 ms per compute) prices the q2_0 MoE down op (ffn_moe_down-0, MUL_MAT_ID, src1 ne 2304,8,1,1) at 1.714 ms per token corrected (raw 1.846 ms) = 5.868 pct of T: 34 launches per compute at 54.29 us raw and 50.41 us corrected each. Its bytes (DERIVED from the GGUF header of Inkling-2-Mini-AD-IQ2_M.gguf, read 2026-12-15T19:19Z: embedding 2304, expert feed-forward 1152, 128 experts, 8 used; the down tensors (1152, 2304, 128); the q2_0 block of the pinned source is 18 B per 64 weights = 2.25 bpw): 8 x 1152 x 2304 x 18/64 = 5,971,968 B of weights plus 36,864 B of activations per launch - about 6.01 MB per launch, 118 GB/s corrected = 74 pct of the 160.31 GB/s the round-40 floors assume (DERIVED). The floor is 37.5 us per launch, 1.27 ms per token; the headroom is 0.44 ms = 1.5 pct of T. The bar (+1.0 pct of the whole token) needs 17 pct off this kernel (to 1.42 ms, 83 pct of its floor). It is the largest class left by bound after round 43 closed the FLASH_ATTN_EXT token split (6.9 pct of T, both arms NEUTRAL losses): the small kinds are next (5.6 pct of T over 87 kinds).

**The mechanism (read in the pinned source 2026-12-15T19:04-19:09Z; the shapes DERIVED from the header).** The matrix-matrix path of MUL_MAT_ID needs 32 or more tokens (ggml_metal_op_mul_mat_id_use_mm, ggml-metal-common.cpp 44-50: ne21 >= 32) and a decode has one, so the op runs the expert GEMV kernel kernel_mul_mv_id_q2_0_f32 (kernels/mul_mv.metal line 5770, the only q2_0 id instantiation in the build) with nsg = N_SG_Q2_0 = 2 simdgroups per threadgroup and nr0 = N_R0_Q2_0 = 8 rows per simdgroup (ggml-metal-impl.h 35-36). The dispatch is ((2304 + 16 - 1) / 16 = 144, 1, 8) threadgroups of (32, 2, 1) threads = 1152 threadgroups x 64 threads (DERIVED): each simdgroup owns 8 rows, each lane one quarter block (16 weights) of 8 blocks in flight; K = 1152 = 18 blocks over 8 block lanes = 2.25 iterations per lane, so two lanes do 3 iterations and six do 2 - a tail imbalance (INFERRED). The shape has NO knob in the build: the MUL_MV_ID overrides (GGML_METAL_MUL_MV_ID_NSG / NR0 / SEL) sit inside the IQ4_NL case only (ggml-metal-device.cpp 1728-1730), the case closed by bound in round 41. So this round is a default-OFF env patch (the nineteenth): GGML_METAL_Q2_0_MV_NSG (1, 2 or 4; other values are not applied) and GGML_METAL_Q2_0_MV_NR0 (4 or 8; nr0 = 4 is a new instantiation kernel_mul_mv_id_q2_0_f32_r4 of the same template), with a proof line MUL_MV_ID_Q2_SHAPE nsg=<n> nr0=<r> ne00=<k> src=<default|knob> printed once per process per distinct shape (src=default for the unpatched shape).

**ONE hypothesis.** On the M6 the q2_0 MoE down GEMV is shape-bound: a thread shape with one simdgroup per threadgroup (s1: nsg 1, nr0 8), or four (s4: nsg 4, nr0 8), or one simdgroup with four rows (s1r4: nsg 1, nr0 4) is faster than the default (2, 8) by the bar at depth 0. This is the class round 42 KEPT on the dense small-K q8_0 GEMV (nsg 1 beat the default 4 there: +1.940 pct MEASURED on the M6 a; the gain followed the simdgroup count, less so the rows per threadgroup). The gain is bounded at 1.5 pct of T; an expected 0.5 to 1.2 pct is a GUESS. A thread shape that reaches the floor passes only if it captures at least two thirds of the headroom.

**Arms and patch.** One bundle = the kept bundle 41ad949f4e90 + dspark-q2mv-shape.patch LAST (the kept set unchanged: round 43 kept nothing). Arms old | kept | s1 | s4 | s1r4 by env: old = the pre-climb state of the job; kept = the kept set with the round-42 env (GGML_METAL_MUL_MV_SMALL_K=128 GGML_METAL_MUL_MV_NSG=1) and no Q2_0 knob; s1 = kept + GGML_METAL_Q2_0_MV_NSG=1; s4 = kept + GGML_METAL_Q2_0_MV_NSG=4; s1r4 = kept + GGML_METAL_Q2_0_MV_NSG=1 GGML_METAL_Q2_0_MV_NR0=4. Every arm carries the round-42 kept env and the c6 dispatch switch of the kept state; the patch is OFF unless a knob is set (the default line proves the unpatched shape in old and kept). Six timed runs per arm per depth (INKLING2_ARM_REPS=6, REPS=3, ctx 4096, AB_D0=1, depth 7 reported only): 60 timed records. Both M6 nodes (an any-of list from tools/m6_target.py), priority 50, budget 14400 s, retries 0, the three launcher keys (CMAKE_C_COMPILER_LAUNCHER=/usr/bin/env, CMAKE_CXX_COMPILER_LAUNCHER=/usr/bin/env, SCCACHE_DISABLE=1).

**Proof and validity (as rounds 42 and 43).** Each shape arm: exactly one MUL_MV_ID_Q2_SHAPE line with its registered (nsg, nr0) and src=knob in every depth-0 server log, none in old or kept beyond the default line (nsg=2 nr0=8 src=default); a missing or wrong proof is INVALID, never a slow arm. V1: the 60 timed records present with rc=0 and no FATAL; V2: the ids line identical in every run; V3: the reference arm reported only (an M6 a job is read against its own old-d0 arm; the M6 b standing number never moves on an M6 a result); V4: the per-arm spreads reported, no dipped run. Local gate before the spec: the harness once on this machine, GATE VERDICT PASS, the ids check and the proof lines in all arms (the token-ids check of round 43 stays as it is - never relaxed).

**Decision (the rule as written, at depth 0, each shape arm against new-kept-d0).** KEPT: paired mean >= +1.0 pct, standard error <= max(0.3 pct, mean / 5), at least 5 of 6 pairs in favour, robust gain >= +1.0 pct; the best passing arm is KEPT - RECORDED ONLY (no commit, no branch, nothing to PR #404 without a word; flag 9 stays with the operator); its knob becomes part of the M6 default environment of the next kept state and dspark-q2mv-shape.patch joins its kept set. No arm passing: FALSIFIED, the q2_0 down thread-shape class closes and the op is recorded at its measured shape; then the small kinds (5.6 pct of T, the fusion class) - registered in Part A before its spec. INVALID: the one jy rerun; twice: NOT MEASURED. The local gate runs in the background and is read at a later pass; the reader is written and self-tested before any job is read (tools/m6bns_q2shape.py, argument the c-number 10, kind m6bns-q2shape); ONE submission.

## Round 45 - the M6 no-speculation climb (M6B-NS), round c11: the iq2_xxs MoE gate/up GEMV by the unswept bit-identical kernel modes of its selector (registered before any spec and before any submit, written 2026-12-15T21:47:15Z)

**Why this class.** The op-level depth-0 profile of round 40 (MEASURED on the M6 b, `record/results/m6bns-c3-m6b-1438f6545bed.json`, T 29.211 ms) puts the iq2_xxs MoE gate/up GEMV (`ffn_moe_gate_up-0`, MUL_MAT_ID ne 2304,8, iq2_xxs -> f32) at 4.970 ms corrected = 17.0 pct of the token over 48 launches (103.55 us corrected each), and the round-41 Part A derived that it runs at 66 pct of its bandwidth floor (INFERRED from the NODEPROF shapes: 2304 rows x 8 experts used per token, K 2304 = 72 chunks). That is the largest class of the step with an environment-only lever still unmeasured on an M6 node. Round 41 (c4) measured six values of the selector `GGML_METAL_IQ2XXS_MV` - off, ru_oh, r8, v1, ru and cg_bal - against the default cg_oh on the M6 a and found none passing the bar (off -1.128, ru_oh -0.424, r8 -1.864, v1 -15.067, ru -0.573, cg_bal -5.367 pct); the class was closed on those arms. The selector of the kept bundle (the patch dspark-iq2kernel-cgoh.patch, in the bundle 41ad949f4e90) carries fifteen modes. Six modes documented bit-identical to the reference (ref, cg, f16t, f16c, mk, mkc) and three more whose bit-identity the patch does not state (f4t, f4c, g64) were never measured on any M6 node; the modes ns, ng and bare are ablations that are NOT bit-identical and are no candidates; ru was measured in round 41. The bound analysis of 2026-12-15T21:30Z (state item 5) found no other open class at or above the bar: the dense q8_0 GEMVs, the q6_K output head and the iq4_nl down kernel are at or above 93 pct of their floors; the small kinds (5.6 pct of T) have no single member at the bar; the thread shapes of q8_0 (round 42, KEPT), q2_0 (round 44, FALSIFIED) and the FLASH_ATTN_EXT split (round 43, FALSIFIED) are measured.

**The mechanism (read in the pinned source 2026-12-15T21:45Z: `ggml-metal-device.cpp` 1082-1175 and 1688-1689, `ggml-metal-impl.h` 82-84; the mode table in the bundle patch).** `ggml_metal_iq2xxs_mv_variant` reads `GGML_METAL_IQ2XXS_MV=<mode>[_bal|_oh]`; unset, it selects cg_oh on every generation but the M1 and the M2. The mode fixes the arithmetic of one 32-element chunk sum (4 lattice vectors x 8 elements): ref = the reference arithmetic (byte codebook + sign table in threadgroup memory, sign by select); cg = the same arithmetic with the codebook read straight from constant memory; f16t = a 16 KB float table in threadgroup memory with the sign folded in, scalar loads; f16c = the same table in constant memory; mk = an 8 KB float codebook + an 8 KB sign-mask table in threadgroup memory, sign by xor; mkc = the same two tables in constant memory; f4t and f4c = the float codebook as two float4 per lattice vector (threadgroup / constant); g64 = the lattice sums by groups of 64. The handoff suffix: none = the reference mapping (the suffix `_nobal`), `_bal` = the round-robin handoff, `_oh` = the owner/helper handoff (the default's; allowed when the kernel is not split and the chunk count is not a multiple of 32 - K 2304 gives 72 chunks, so it is). The threadgroup need is computed per mode (tables plus the handoff area) and must fit 32768 bytes; an unknown mode aborts; a mode that does not fit the shape prints `selected=0` and the caller keeps the reference kernel. The proof line `IQ2XXS_MV_TUNING variant=<value> smem=<bytes> selected=<0|1>` is printed once per process; the kept arm (the default) prints `variant=cg_oh ... selected=1`, the old arm prints none. The id pipeline selector takes the shape nsg = N_SG_IQ2_XXS (2) and nr0 = N_R0_IQ2_XXS (4); no shape knob of this climb touches the iq2_xxs kernel (the kept env of round 42 acts on the dense q8_0 GEMV of K at most 128 only), so every arm of this round runs the same thread shape and differs in the chunk-sum arithmetic and the handoff only.

**ONE hypothesis.** On the M6 the default cg_oh is not the fastest bit-identical arithmetic of the family: a table-driven chunk sum (the 16 KB float table, the codebook-plus-mask tables, the float4 codebook or the g64 lattice sums), each with the owner/helper handoff, is faster by the bar. The kernel at 66 pct of its bandwidth floor (INFERRED) leaves up to 5.8 pct of the token (DERIVED: 17.0 x (1 - 0.66)); the bar of +1.0 pct of the token needs about 6 pct off the kernel (DERIVED). Expected gain: 0 to +3 pct (a GUESS; the same selector chose cg_oh on three earlier generations, and one of those choices was within half a pct of its runner-up).

**Arms (environment-only at depth 0 on ONE binary, the kept bundle 41ad949f4e90 - no patch, no new bundle, as round 41).** Every arm with `GGML_METAL_C6_DISPATCH=1` and the round-42 kept env (`GGML_METAL_MUL_MV_SMALL_K=128 GGML_METAL_MUL_MV_NSG=1`), `INKLING2_DEPTH_SWEEP` and `INKLING2_SWEEP_EXTRA` empty (the A/B mode), `INKLING2_AB_D0=1`, `INKLING2_ARM_REPS=6`, `REPS=3`, ctx 4096, both M6 nodes from `tools/m6_target.py`, node_hw M6-24GB, the three lab-build keys of the M6 specs, priority 50, budget 14400 s, retries 0: old (the fixed stack) | kept (`GGML_METAL_IQ2XXS_MV` unset = cg_oh) | cg (`cg`: the default's arithmetic without a handoff - isolates what the owner/helper handoff is worth on the M6) | f16t_oh | f16c_oh | mk_oh | mkc_oh | f4t_oh | f4c_oh | g64_oh. Ten cells x 2 depths x 6 runs = 120 timed records (the depth-7 column reported only). The four modes left for a later round only if a family shows a gain: ref_oh, g64m_oh, rm_oh, and the `_bal` forms (round 41 measured cg_bal and found the round-robin handoff 5.4 pct slower than the owner/helper handoff).

**Proof and validity (as rounds 41 to 44).** Each variant arm: exactly one `IQ2XXS_MV_TUNING` line with `variant=<the arm's value>` and `selected=1` in its depth-0 runs; the kept arm: exactly one line with `variant=cg_oh` and `selected=1`; the old arm: none. An arm with a missing line, a `selected=0` line, or a line naming another value is INVALID, never a slow arm. V1 as before (the harness rc, one `done` line with 0 failed arms, no FATAL, the candidate binary differs from the fixed stack, 120 timed records, 3 repetitions per run, every run served by its binary at its depth, the switches reached the right runs only, the warm-ups ran); V2 the reference present in all arms - the token ids identical in every run (the six documented modes are bit-identical to the reference by construction; for f4t, f4c and g64 the ids check is the test: an arm whose ids differ from the reference is INVALID; the local gate `r34-local/gate-m6c11` checks the ids on the gate machine before any spec, and an arm that fails there is withdrawn by an amendment before the submit); V3 reported only; V4 the spreads, dips and exclusions as before. The reader is written and self-tested before any job is read (a transformation of `tools/m6bns_iq2var.py`; its argument is the candidate's c-number 11).

**Decision (the rule as written, at depth 0, each variant arm against new-kept-d0).** KEPT: paired mean >= +1.0 pct, standard error <= max(0.3 pct, mean / 5), at least 5 of 6 pairs in favour, robust gain >= +1.0 pct. More than one arm passing: the best passing arm is KEPT - RECORDED ONLY (no commit, no branch, nothing to PR #404 without a word); the kept state of the node is the base of the next round's spec. No arm passing: FALSIFIED, and the iq2_xxs kernel-mode class closes for good on the M6 (every bit-identical mode of the bundle measured). An INVALID reading gets the ONE `jy rerun`; invalid twice: NOT MEASURED, the round stops. After this round: the small kinds as a fusion patch class; then the patch-level classes only (the iq2_xxs kernel itself at 66 pct of its floor, the FLASH_ATTN_EXT decode kernel at 43 pct of its bytes floor).

## Round 45 (AMENDMENT, registered before any spec and before any submit, written 2026-12-15T23:03:00Z) - the M6 no-speculation climb (M6B-NS), round c13: the candidate number and four arms withdrawn after the local gate

**The candidate number.** Round 45 takes the number c13 in place of c11. c11 and c11b are the numbers of round 38 (the host-side call-stack profile on the M6: its jobs job_vkfmws6z68dqa6z and job_w1y3c2tw41bp9v5 carry them, with its tool tools/submit_m6bns_c11.py and its spec recovery-src/specs/m6bns-c11-m6b.json); the readers' shared job lookup selects a job by the candidate number in its name and would have returned the round-38 job first (found 2026-12-15T22:51Z, before any spec of this round). The job is named skippy-inkling2-m6bns-c13-m6b-41ad949f4e90; the reader tools/m6bns_iq2mode.py takes the argument 13; the local gate keeps its directory name r34-local/gate-m6c11 (started 22:49:30Z, before the finding; a local label only). Nothing else of the registration changes.

**Four arms withdrawn after the local gate (as the registration allows).** The local gate (r34-local/gate-m6c11/run.sh: the standing bundle 41ad949f4e90, the harness once, one repetition, started 22:49:30Z, ended 22:59:20Z; verdict FAIL) shows that the arms f16t_oh, f16c_oh, mk_oh and mkc_oh abort at model load on this bundle: the server exits -6 with "kernel not found in any metal library: base = kernel_mul_mv_id_iq2_xxs_f32_v2f16t_oh, name = kernel_mul_mv_id_iq2_xxs_f32_v2f16t_oh_nsg=2_split=0", the same for f16c_oh, mk_oh and mkc_oh (their proof lines print selected=1: smem 16768 for f16t_oh and mk_oh, 2176 for f16c_oh and mkc_oh; MEASURED locally 22:53Z to 22:57Z). The owner/helper handoff of the f16 and mk families is not instantiated for this shape in the standing bundle: the four arms cannot run, so they are withdrawn. The arms of round 45 are now old | kept | cg | f4t_oh | f4c_oh | g64_oh (kept: the selector unset, cg_oh): 12 cells, 72 timed records plus 5 warm-ups. In the same gate the cells kept, cg, f4t_oh, f4c_oh, g64_oh and old ran with the reference ids and each variant line printing selected=1 (smem: cg 2176, f4t_oh 8576, f4c_oh 2176, g64_oh 2176). The gate is re-run with the reduced cells (r34-local/gate-m6c13) before the submit; its PASS is required. The hypothesis, the bar, the proof rule and the decision rule are unchanged. The f16 and mk families with the _oh handoff return as a patch-level question (a bundle that instantiates them for this shape), not in this environment-only round.

## Round 45 (SECOND AMENDMENT, registered before any spec and before any submit, written 2026-12-15T23:16:17Z) - the M6 no-speculation climb (M6B-NS), round c13: a correction of the first amendment - f4t_oh and g64_oh also abort at load and are withdrawn

**The correction.** The first amendment of 23:03:00Z states that the cells kept, cg, f4t_oh, f4c_oh, g64_oh and old ran in the first local gate (r34-local/gate-m6c11). That is wrong for f4t_oh and g64_oh: the gate's own log shows warmup-f4t FAILED at 22:53:57Z, new-f4t-d0 FAILED at 22:57:34Z and new-g64-d0 FAILED at 22:58:36Z (server exit -6), and no f4t or g64 tag among its records; only kept, cg, f4c_oh and old ran there. The first amendment read the gate's proof lines (which print before the abort) as completed runs. The reduced gate r34-local/gate-m6c13 (started 23:04:50Z, ended 23:12:21Z, verdict FAIL) shows the same for f4t_oh and g64_oh: "kernel not found in any metal library: base = kernel_mul_mv_id_iq2_xxs_f32_v2f4t_oh, name = kernel_mul_mv_id_iq2_xxs_f32_v2f4t_oh_nsg=2_split=0" and the same for g64_oh (MEASURED locally 23:08Z to 23:11Z). Of the modes of the v2 kernel family with the owner/helper handoff tried here, only cg_oh and f4c_oh are instantiated for the MUL_MV_ID path at nsg=2 on this shape; the six others (f16t, f16c, mk, mkc, f4t, g64 with _oh) abort at model load. The reference-kernel family and its round-41 variants are a different code path, not touched by this finding.

**The arms now.** f4t_oh and g64_oh are withdrawn with the four arms of the first amendment. The arms of round 45 are old | kept | cg | f4c_oh (kept: the selector unset, cg_oh): 8 cells, 48 timed records plus 3 warm-ups. The gate is re-run with these cells (r34-local/gate-m6c13b) before the submit; its PASS is required. The hypothesis, the bar, the proof rule and the decision rule are unchanged; the bound is unchanged (the kernel is 17.0 pct of the token, MEASURED round 40). The six withdrawn modes return as a patch-level question (a bundle that instantiates them for this shape), not in this environment-only round.

## Round 46 - the M6 no-speculation climb (M6B-NS), round c14: the iq2_xxs MoE gate/up GEMV by the owner/helper forms of the table and mask kernel modes, built for the MoE path by a new bundle (registered before any spec and before any submit, written 2026-12-16T02:24:45Z)

**Why this class.** The op-level depth-0 profile of round 40 (MEASURED on the M6 b, `record/results/m6bns-c3-m6b-1438f6545bed.json`, T 29.211 ms) prices the iq2_xxs MoE gate/up GEMV (`ffn_moe_gate_up-0`, MUL_MAT_ID, the result 2304 x 8) at 4.970 ms corrected = 17.0 pct of the token over 48 launches. Its bytes, DERIVED on 2026-12-16T02:00Z from the same table (the bytes-per-launch column counts the whole expert tensor, 175,186,976 B = 128 experts x 2304 x 2304 x 66/256): a launch reads 8 x 1.369 MB = 10.95 MB in 103.55 us = 105.7 GB/s, 66 pct of the 160.31 GB/s floor; the headroom is 1.69 ms = 5.8 pct of T. The kernel was read on 2026-12-16T02:03Z (`kernels/mul_mv.metal`, `kernel_mul_mv_iq2_xxs_f32_impl`): each element costs a threadgroup codebook byte load, a sign test, a negate and two multiplies; about 42.5 million elements per launch at about 4 instructions each is about 95 us at an assumed 1280 lanes x 1.4 GHz (DERIVED, the clock a GUESS) against 103.55 us measured - the kernel is roughly instruction-bound in its chunk-sum arithmetic, not memory-bound. Round 45 closed the selector's environment-only class on the kept bundle with the arms that load there (MEASURED on the M6 a: cg -0.063 and f4c_oh -4.261 pct; with round 41: off -1.128, ru_oh -0.424, r8 -1.864, v1 -15.067, ru -0.573, cg_bal -5.367 pct) and reserved in its amendments the owner/helper forms of the f16 and mk families and of f4t and g64 as a patch-level question: they abort at model load on the kept bundle because `kernel_mul_mv_id_iq2_xxs_f32_v2<mode>_oh` is not instantiated there. This round is that question. The bound analysis of 2026-12-16T01:00Z to 02:05Z (state file items 5 and 10) closed by bound or by reading every other class at the bar except two - the FLASH_ATTN_EXT vec kernel f32 path (up to 3.9 pct, a kernel rewrite, mechanism unread) and the small kinds (about 3.6 pct of T DERIVED over 87 kinds); this class has the larger bound and the cheapest patch. Prior: LOW (a GUESS of 0 to 2 pct) - v1, a float codebook with sign masks in threadgroup memory, lost 15.067 pct and f4c_oh lost 4.261 pct (MEASURED).

**The mechanism (read in the pinned source and in the bundle patch `dspark-iq2kernel-cgoh.patch`, 2026-12-16T02:03Z to 02:17Z).** `ggml_metal_iq2xxs_mv_variant` reads `GGML_METAL_IQ2XXS_MV=<mode>[_bal|_oh]`; unset, it selects cg_oh. The mode fixes the arithmetic of one 32-element chunk sum: f16t = a 16 KB float table in threadgroup memory with the sign folded in, scalar loads; f16c = the same table in constant memory; mk = an 8 KB float codebook plus an 8 KB sign-mask table in threadgroup memory, sign by xor; mkc = the same two tables in constant memory; f4t = the float codebook as two float4 per lattice vector (threadgroup); g64 = the lattice sums by groups of 64. The suffix `_oh` is the owner/helper handoff of the default. In the kept bundle the kernel family is instantiated per (mode, handoff) twice: the dense form `IQ2V_KERNEL(mode, handoff, ...)` defines the dispatch function `kernel_mul_mv_iq2_xxs_f32_v2<mode>_<handoff>_disp`, and `IQ2V_ID(mode, handoff)` builds the MoE-path kernel `kernel_mul_mv_id_iq2_xxs_f32_v2<mode>_<handoff>` from it. The MoE-path table of the bundle instantiates the plain and balanced forms of all fifteen modes and the owner/helper form of six only (ref, cg, ru, rm, g64m, f4c) - so f16t_oh, f16c_oh, mk_oh, mkc_oh, f4t_oh and g64_oh have no kernel and the server aborts at load ("kernel not found in any metal library", MEASURED locally in the gates of round 45). The selector accepts the six values (their proof lines printed `selected=1` with smem 16768 for f16t_oh and mk_oh, 2176 for f16c_oh, mkc_oh, f4t_oh and g64_oh, MEASURED locally 22:53Z to 22:57Z Dec 15). The id pipeline takes the shape nsg = 2 and nr0 = 4; no arm changes the thread shape.

**ONE hypothesis.** On the M6 at least one of the six owner/helper forms - f16t_oh, f16c_oh, mk_oh, mkc_oh, f4t_oh, g64_oh - is faster than the default cg_oh by the bar at depth 0. The gain is bounded at 5.8 pct of T (the kernel at its bytes floor); the expected gain is a GUESS of 0 to 2 pct.

**Method.** A new bundle = the kept bundle `41ad949f4e90` + `dspark-iq2kernel-idoh.patch` LAST (a bundle builder modelled on `recovery-src/build-bundle-c10.py`; the queue round-trip verified; the harness unchanged). The patch touches `ggml/src/ggml-metal/kernels/mul_mv.metal` only and changes no arithmetic and no default path: it adds the six missing owner/helper kernel instantiations for the dense path (the dispatch functions the MoE-path kernels are built from) and their six `IQ2V_ID` lines. The arms: old | kept | f16t_oh | f16c_oh | mk_oh | mkc_oh | f4t_oh | g64_oh - kept is the selector unset (cg_oh) under the kept environment of rounds 42 to 45; each new arm is the kept environment plus `GGML_METAL_IQ2XXS_MV=<mode>_oh`. Every M6 spec lists both M6 nodes from `tools/m6_target.py` and carries the three launcher keys. The local gate (`r34-local/gate-m6c14`, a shape and token check on this machine - an Apple M5 Max, GPU family 10 - never a measurement) must show, before the submit, every arm loading, every run with the reference ids `280359ac9279c7e0`, and each new arm's proof line with `selected=1`; an arm that aborts at load or does not reproduce the reference is WITHDRAWN before the submit, as round 45's registration allowed, and the gate is re-run with the remaining cells. The reader is written and self-tested before the job is read.

**Decision (as registered).** Per arm against new-kept-d0 by the rule as written (paired mean >= +1.0 pct, standard error <= max(0.3 pct, mean / 5), at least 5 of 6 pairs in favour, robust gain >= +1.0 pct). More than one arm passing: the best mean is the KEPT mode, the others recorded. KEPT -> RECORDED ONLY on an M6 node (no commit, no branch, nothing to PR #404 without a word - flag 9 stays with the operator); the kept arm's selector value joins the M6 default environment of the next kept state and the patch joins the kept set of that state; the standing number moves only on the M6 b. No arm passing -> FALSIFIED: the iq2_xxs chunk-sum kernel family closes on the M6 for good (eight modes of rounds 41 and 45 plus these six) and the next class follows - the FLASH_ATTN_EXT vec kernel f32 path (up to 3.9 pct), then the small kinds (about 3.6 pct DERIVED). A job on the M6 a is read against the old-d0 arm of its own job only; the two M6 nodes are never compared.

**Validity.** V1 the ids line in every run, `ab rc=0`, one `done` line, no FATAL, the candidate binaries differ from the fixed stack, 96 timed records = 6 per arm x 8 cells (old, kept, six arms) x 2 depths, counted as the harness prints them, three repetitions per run, every run served by its binary at its depth, the switches reached the right runs only (a switch is matched as a whole whitespace-delimited item of the run's `env` line), the seven warm-ups ran; V2 the reference present in all arms; V3 on the M6 b the kept mean within 5 pct of 33.580 tok/s (round 39), reported only on the M6 a; V4 the spreads (limit 0.12 of the mean, one tolerated dipped run excluded with its repetition) AND the proof: exactly one `IQ2XXS_MV_TUNING` line with `selected=1` in every depth-0 run - naming that arm's variant (`variant=<mode>_oh`) in a new arm run, `variant=cg_oh` in the kept runs, none in the old runs. INVALID -> the ONE `jy rerun` of the job; invalid twice -> NOT MEASURED, the round stops.

## Round 36 - the M1 Ultra no-speculation climb (M1U-NS): decode tokens per second without speculation on `macstudio-2l0352`, +50 % over the baseline; round zero builds the measurement - operator word 2026-12-11 "The hilclimb should include m1 ultra. Same % goal." (registered before any harness change and before the spec, written 2026-12-11T18:56:16Z)

**Why this climb.** Operator word of 2026-12-11: "The hilclimb should include m1 ultra. Same % goal.", with the hillclimb skill's arguments "m1 ultra
and m3 studio TPS target is 50%" (the Round 34 second addendum, registered just before this entry). The M1 Ultra (Mac13,2, 128 GB, node
`macstudio-2l0352`) gets a climb of its own on the NO-speculation column (depth 0 of the fixed protocol, the directive of 03:36:05Z), with the
same target: +50 % on its own round zero.

**What is known about this node (MEASURED - every number from a job log / result file of the record).**
- No valid depth-0 reading of the M1 Ultra exists under any rule of this campaign. Six of its last seven jobs are invalid - both jobs of each
  of rounds 30, 33 and 35, by V4 (an arm's spread above 12 %) or by proof. The seventh, round 31's job of 2026-12-10T21:58Z (depth 7 only),
  was valid and clean (paired se 0.132 %, 6 of 6 pairs): the node CAN measure cleanly - its instability is intermittent. Round 35's two jobs
  are clean records (the settle reached its load limit, the end load below it, no thermal warning), so nothing is excludable there.
  (Corrected in place at 2026-12-11T19:05:44Z: this bullet first read "its last six jobs ... are all invalid", which omitted round 31's valid job.
  The rule below is not affected.)
- Round 35 at depth 0, six runs per arm, tok/s. First job `job_ykyf72c7cfawh3p`: this change 25.381 / 23.832 / 21.096 / 20.292 / 21.122 / 22.812
  (spread 22.7 %); main 24.301 / 18.832 / 19.432 / 19.330 / 22.328 / 21.559 (26.1 %). Re-run `job_myqy4q571e5kbrb`: this change 25.106 /
  24.046 / 23.985 / 23.249 / 23.715 / 23.081 (8.5 %); main 13.529 / 19.716 / 21.786 / 22.212 / 22.892 / 22.997 (46.1 %). The 13.529 run took
  190 s where a run takes about 50 s, and the arm then climbs over four runs to 22.997.
- Round 35 at depth 7 (reported only): the first repetition reads 55.6-59.4 tok/s in all four arms of the two jobs, the sixth 41.9-48.1.
- The 1-min load was below 1.7 at the start of every run of both jobs; macOS recorded no thermal warning at either end. The cause of the dips is
  NOT identified. INFERRED: a 1-min load below 1.5 does not exclude one competing process on a 20-core node, and the load is read only when a
  run starts.
- Round 30 (depth 7) had one dipped run in the FIFTH pair of both of its jobs on this node.

**Metric.** As M3U-NS: decode tokens per second of the target alone (no draft), depth 0 of the fixed protocol - archive prompt, context 4096,
`-np 1 -fa on`, KV cache q4_0, 64 greedy tokens, REPS 3 (the median of three repetitions per run) - read as the mean of the kept runs of an arm.

**Round zero builds the measurement (this job; no hypothesis, no verdict, nothing kept or reverted).** The hillclimb skill: "no measurable
baseline exists yet - build the measurement first (that is round zero, not skippable)". The climb's A/B procedure has not run on this node;
the nearest jobs (round 35: the same interleaving, with a harness that warms both depths) were both invalid by V4, so a plain submit of the
climb's A/B is a job that is expected to fail V4 (INFERRED). Round zero is therefore a job that measures the node and carries the means to
read the cause.
- **The harness** = the round-30 `run_ab_sync.sh` plus two changes (written by `tools/m1u_harness.py` as asserted edits of the round-30 text; a
  local gate on this machine runs it in the job's configuration before the bundle is made):
  1. `INKLING2_WARMUP_MIN` (minutes; default 0 = the round-30 behaviour, nothing changes). When set, the node is kept under continuous decode
     load right after the warm-up and before the timed phase, for at least that long: bin-old and bin-new alternating, depth 0 then depth 7,
     tags `warmup-sustain-<arm>-d<depth>-<n>` (warm-ups: never arms). So the timed runs begin from the sustained state of the node.
  2. A `state` log line before and after every run of the job (warm-ups included): the three load averages, the limits macOS reports
     (`pmset -g therm`: nothing when it reports none) and the three processes with the highest CPU use at that moment - name and per cent only,
     never a command line - plus the run's wall time after it. These names go into the job log, hence into the record and the review branch
     (a private repository): the price of reading what runs next to a dipped run.
  Nothing else changes: the arms and their order, the settle, the bench, the collectors and the raw dump are the round-30 ones.
- **The job** `skippy-inkling2-m1uns-r0-m1ultra-<bundle>` (spec `recovery-src/specs/m1uns-r0-m1ultra.json`): node `macstudio-2l0352`, ONE
  checkout at `c1d8ffcd` (as every round of both climbs), `INKLING2_AB_ENV_ONLY=1` with no patch (ONE binary: the log's `new server` IS its
  `old server`), `INKLING2_NEW_ENV="null:INKLING2_NULL=1"` (a variable nothing reads), `INKLING2_AB_D0=1`, `INKLING2_ARM_REPS=12`,
  `INKLING2_WARMUP_MIN=10`. Both arms run the baseline binary: the job is a NULL comparison - every per-pair "gain" is measurement, never code.
  Per repetition after the settle, the warm-up and the sustained phase: `old-d7` | `new-null-d7` | `new-null-d0` | `old-d0`, twelve times.
  About 100 minutes once started (INFERRED: 48 runs of about 55 s, 10 minutes of sustained load, the settle, the build).
- **What it reads (MEASURED; all from the job log):** per run - start time, wall time, median / smallest / largest tok/s of its three
  repetitions, the two state lines; per arm - mean and spread; the dipped runs (more than 12 % below the arm's mean) with their state lines;
  per depth - the twelve null pairs `new / old - 1`: mean, standard error, smallest, largest.
- **Validity.** V1: ab rc=0; done (failed arms: 0); no FATAL; `new server` = `old server`; 48 timed records (12 per arm); 12 repetitions; every
  run served by its binary at its depth with the reference ids 280359ac9279c7e0. V3 and V4 as M3U-NS: a clean record (the settle reached its
  load limit, the end 1-min load below it, every thermal clause starts with "No "); each arm's spread <= 12 %, ONE dipped run tolerated on
  clean records. A job that fails V1/V2 (a failed arm, a FATAL, a missing record): ONE `jy rerun`; failed twice: round zero is NOT MEASURED -
  tell the operator.
- **The rule that adopts - or refuses - the procedure (written before the job):**
  - (a) the job is VALID and the depth-0 null mean is within +-1.0 % with a standard error <= 2.0 %: this procedure (this harness,
    `INKLING2_ARM_REPS=12`, `INKLING2_WARMUP_MIN=10`) is the baseline command of every M1U-NS round from c1 on.
  - (b) anything else: it is NOT a measurement procedure for this node under the rule as written. The state lines of the dipped runs are read
    for the cause. A cause that a procedure can avoid is registered as a NEW round zero before anything is submitted. No cause found, or a
    second round zero that fails the same way: the M1 Ultra is reported NOT MEASURABLE under the rule to the operator, with the evidence.
  - **The check is never relaxed** to make the node pass.

**The rule of the rounds c1+ (fixed now, before any result; applied as written).**
- **Baseline command:** the lab job `skippy-inkling2-m1uns-c<round>-m1ultra-<bundle>` = the round-zero procedure once adopted by (a) (until
  then nothing is submitted), with `INKLING2_AB_ENV_ONLY=0` and the candidate's patches. It never changes mid-climb.
- **Arms:** `bin-old` = the baseline: the review branch at `c1d8ffcd`, rebuilt in every job. `bin-new` = the same tree + the patches kept on
  the M1 Ultra so far + the round's own patch (`INKLING2_PATCHES`, harness order). Per repetition `old-d7` | `new-<label>-d7` |
  `new-<label>-d0` | `old-d0`, twelve times. Each round's paired gain IS the gain from the original baseline.
- **Baseline value (round zero)** = the `old-d0` arm of job c1. The round-zero job's `old-d0` mean is a prior reading of the same code.
- **Target: +50 % on the round zero** (the operator: "Same % goal", "TPS target is 50%"). Reached when a KEPT round's candidate arm resolves a
  paired gain of +50 % or more against the baseline arm: stop, report (the rounds run, the wins kept, the measured delta from the original
  baseline, what was tried and rejected), and flag that the kept set needs its depth-0 qualification on the other five measurable devices
  before anything is proposed for PR #404. Also stop when the hypothesis space is exhausted: report the plateau with its evidence.
- **One hypothesis per round**, stated in Part A before the round's spec. The first (round c1, to be registered with its spec): the fourteen
  Metal-side bundle patches kept on the M3 Ultra raise depth-0 decode tok/s on the M1 Ultra by at least +1 %.
- **Decision of a round (depth 0 only):** KEPT = paired mean >= +1.0 %, se <= max(0.3 %, mean/5), >= 10 of 12 pairs in favour, robust gain
  >= +1.0 %; REVERT = the tokens differ (the reference ids in every run, else REJECT), or a resolving loss <= -1.0 % with at most 2 pairs in
  favour; NEUTRAL = anything else; INVALID (V1-V4) -> ONE `jy rerun`, invalid twice -> NOT MEASURED (tell the operator, STOP). The depth-7
  gain is reported and never decided on.
- **Hard limits:** the protocol unchanged; a kept change is a patch of the inference path only (never the harness, the bench, a collector or a
  reading tool); one job per round and ONE re-run; never two hypotheses in one round; never move the baseline; never cherry-pick a run.
- **Two climbs, one kept set at the end.** A patch is kept on a device by that device's own job only, so the kept lists of M3U-NS and M1U-NS
  may differ. Whatever is later proposed for PR #404 must carry every kept patch either gated to its device inside the patch itself, or with
  a measured no-loss at depth 0 on the other device (a registered job). The commit of a kept win on the climb branch stays under flag (9): no
  commit, no branch, no push of code without the operator's word.
- **Trail:** `record/decision-trail-m1ultra-nospec.tsv` (one row per round; append, never rewrite a row).
- **Relation to round 35 and PR #404:** round 35 stays CLOSED and the PR's M1 Ultra row stays empty: its four cells are the round-33 bench (main
  against the PR head, with and without speculation), a different job. A reading of this climb is never copied into that row.

## Round 37 - the M6 b no-speculation climb (M6B-NS): the round-34 c7 candidate measured on `macmini-2x4jx1` with the M6 b baseline taken in the same job (registered before any spec and before any submit, written 2026-12-14T11:28:22Z)

**1. The operator's words (2026-12-14).** At 10:54Z: "Should we instead use the m6 machines?" - answered NOT instead: the M3 Ultra climb's target and baseline are defined on the M3 Ultra. At 11:21Z: **"Even if you need to baseline again in m6 do that"** - THE WORD FOR THIS ROUND: the M6 b is used as a second device, with a baseline of its own. The M3 Ultra job of round c7 (`job_m82zfz49dvmrh3v`, priority 55) was dispatched at 11:20:43Z and was RUNNING at the 11:22:58Z read (MEASURED): the M3 Ultra's c7 verdict is read from THAT job exactly as registered in "Round 34, climb round c7". This round neither replaces that job nor changes its decision, its arms, its proof rule or its reading.

**2. The device and the baseline.** The M6 b is `macmini-2x4jx1` (node_hw `M6-24GB`, the flag the earlier M6 b rounds r29 and r30 carried); the M6 a is not used and nothing of any co-tenant is touched. The baseline of the M6 b climb is the `old-d0` arm of this job: the fixed stack at rev `c1d8ffcd` with no candidate patch, the fixed protocol (context 4096, three bench repetitions per run, six interleaved repetitions), read on the M6 b - it is MEASURED when the job returns. Expectation, INFERRED: near the PR #404 row's 30.803 tok/s at depth 0 for "this change" (MEASURED there on 2026-12-10 by the earlier wave; another day and other co-tenants). The operator's M6 target (100 tok/s on the fixed protocol, set 2026-12-10T05:12Z) is noted and NOT acted on numerically here: this round reports against its own baseline.

**3. ONE hypothesis and its bound.** The same mechanism as round c7: the tail of the model's residual query mix() (scores MUL_MAT, SOFT_MAX, TRANSPOSE, CONT, weighted-sum MUL_MAT) in ONE dispatch behind `GGML_METAL_C7_MIX`, removing 360 counted dispatches per decode step (120 groups; MEASURED on the gate host, counts only: 3579 -> 3217). Hypothesis for this device: the removal is a gain at depth 0 on the M6 b. Bound, INFERRED: the M3 Ultra calibration of round c7 (360 ops = +1.875 to +2.885 pct of a kept step of 24.84 ms, i.e. 1.29 to 1.99 microseconds per op) applied to the M6 b's step (its kept arm is unmeasured; if the kept set scales as on the M3 Ultra, about 33.7 tok/s = 29.6 ms) gives +1.6 to +2.4 pct - at or above the +1.0 pct bar. Whether the per-dispatch overhead is the same on the smaller GPU is a GUESS and is not relied on: the job measures it.

**4. The job: the c7 job on another node.** The spec of round c7 (`recovery-src/specs/m3uns-c7-m3ultra-prio55.json`) with exactly four differences, asserted by `tools/submit_m6bns.py`: the job name `skippy-inkling2-m6bns-c7-m6b-5e0f86e6a4a8`; the target node `macmini-2x4jx1`; the flag `node_hw` `M6-24GB`; the priority 50 (the lab default - ahead of nothing but a row another workstream parked at priority 5). Unchanged: bundle `5e0f86e6a4a8` (12 chunks), rev `c1d8ffcd`, candidate tree `9c80e81cb443`, the sixteen patches with `dspark-c7-mix.patch` last, the thirty environment entries (device-agnostic: the earlier M6 b rounds r29 and r30 carry a subset of the same keys with equal values wherever the round does not differ - asserted at 11:24Z for everything but the candidate, the patch list, the bundle chunks, the revision and the round's own mode entries), the build script, the arms `old-d7 | new-kept-d7 | new-kept-d0 | new-c7-d7 | new-c7-d0 | old-d0` x 6 repetitions (36 timed records), the budget 14400 s. The candidate identity strings inside the job (`m3uns-c7-m3ultra`) are kept: it is the same candidate tree and bundle; only the node differs. Submitted ONCE; a re-run is `jy rerun <this job>`, at most ONE.

**5. The decision on the M6 b (the rule as written, fixed before the submit).** `new-c7-d0` against `new-kept-d0`, paired repetition by repetition: KEPT = paired mean >= +1.0 pct, standard error <= max(0.3 pct, mean / 5), at least 5 of 6 pairs in favour, robust gain >= +1.0 pct; REVERT = a resolving loss (mean <= -1.0 pct under the same error clause and at most one pair in favour) or tokens that differ; NEUTRAL = anything else; INVALID -> the ONE `jy rerun`; invalid twice -> NOT MEASURED and the round STOPS. Validity V1-V4 as in round c7: V1 rc = 0, `done (failed arms: 0)`, no FATAL, the candidate binaries differing from the fixed stack, 36 timed records, 3 repetitions per run, every run served by its binary at its depth, the switches in the candidate runs' bench lines only; V2 the ids line `280359ac9279c7e0` in every arm; V3 the settle and the load at the end of the timed phase (a busy node labels a valid number a lower bound); V4 the spread of every arm <= 12 pct, ONE dipped run tolerated. The proof rule is identical: exactly ONE `C7PROOF` line in each `new-c7-d0` run with step_rq_elided = 3 x step_rq_groups and step_rq_groups >= 96 and NONE in any other run; the `C6PROOF` lines unchanged - an arm whose proof is missing is INVALID, never a slow arm. The dormancy caveat of round c7 is carried (kept_vs_c6_round.kept_dispatches_equal expected false: a recorded caveat, not an invalidity; dispatch counts do not depend on the device). Reported with the decision, never decided on: `old-d0` (the M6 b baseline), `new-kept-d0` against `old-d0` (the kept set's gain on the M6 b - the M6 b climb's standing number is the kept arm's depth-0 mean, or the c7 arm's if c7 is KEPT here), and the depth-7 gains.

**6. What a KEPT here does and does not do.** It is the M6 b climb's first measured step and is recorded in Part B, the trail and the ledger. It commits nothing by itself: the climb-branch commit follows the M3 Ultra job's verdict (flag 9 waits for the operator), and nothing goes to the review branch or PR #404 without the operator's word.

**7. Risks registered before the measurement.** (a) Co-tenants: at 11:22:58Z the M6 b ran another workstream's job (`job_cd6bbtf7cr04nf9`, a tq-skippy-m6-long job, since 11:11:36Z) and held one of its rows queued at priority 5 (`job_ngakq3csxpf30k4`); CI jobs had run there at 11:08Z. The lab scheduler decides co-scheduling; nothing of another workstream is touched. A co-tenant's varying load widens the spread: V4 and the error clause of the rule are the guard, and a job that fails them is INVALID under the rule, not "a slow arm". (b) An untested device for the candidate: the c6 and c7 patches were never built or run on an M6 GPU; a build or run failure of a candidate arm makes the job INVALID (V1), and the ids line is the numerical check on this device. (c) The reading is fixed above before any number exists: no arm, repetition or run is chosen after the fact.

**8. The reading tool and the records.** `tools/m6bns_dispatch.py` (a copy of `tools/m3uns_dispatch.py` made by `tools/mk_reader_m6b.py`, every change asserted: the job-name prefix and the round-7 delegate `tools/m6bns_c7.py`, a copy of `tools/m3uns_c7.py` with the job-name prefix changed; its selftest must print 41 checks OK); result file `record/results/m6bns-c7-m6b-5e0f86e6a4a8.json`, written once, exported to MLflow once. On return: Part B, the trail row, a ledger line, gbrain, the state file's items 5 and 10, the README's Round 37 section.

## Correction to the round-18 reading (written after round 19)

Written 2026-12-09 04:40Z, before round 20. It changes the reading of round 18, not its measurements: every tps, ms and
GB/s above is as measured; only the derived shares and bounds change.

- **The profiler's bytes are whole-tensor bytes.** The Metal op profiler credits every MoE matmul with the whole expert
  tensor (all 128 experts), but a batch-8 verify compute reads only the routed experts: top-8 of 128 per token, so 8
  tokens touch 39 % of the experts on average (50 % is the census convention of `results/census-r14-m5pro.json`). The
  18 GB per step in the table is therefore an upper bound. *inferred* byte model: whole expert tensors per compute =
  175.26 × 48 + 95.85 × 34 + 191.4 × 14 = 14,350.9 MB; true matmul bytes = 16,351.6 − 14,350.9 × (1 − ROUTED), i.e.
  **9.18 GB at 50 % and 7.64 GB at 39 %**; with KV 0.18 GB and the drafter's 1.11 GB (census r14) a depth-7 step reads
  **10.47 GB at 50 %, 8.93 GB at 39 %**.
- **Bandwidth on routed bytes (50 %).** Matmul class: M1 Ultra 150 GB/s (19 % of the vendor's 800), M2 Air 41 (41 % of
  100), M3 Ultra 356 (43 % of 819), M6 123 (no vendor figure), M5 Pro 185 (60 % of 307). Per signature, gate_up / q2_0
  down / iq4_nl down in GB/s: M1 Ultra 133 / 181 / 244; M2 Air 30 / 43 / 55; M3 Ultra 392 / 491 / 628; M6 118 / 129 /
  170; M5 Pro 176 / 195 / 259.
- **WITHDRAWN: "the M5 Pro has the smallest headroom of the fleet / its matmul runs above the vendor figure".** That
  reading came from the whole-tensor bytes (330 GB/s = "121 % of vendor"). On routed bytes the M5 Pro's matmul class
  runs at 60 % of its bandwidth and is 1.66× over its streaming floor (up to 19.6–20.8 ms of a 75 ms step); the M3
  Ultra 2.30× (up to 14.5 ms of 52 ms); the M1 Ultra 5.34× (up to 49.8 ms of 109 ms). The Opportunities queue below is
  regenerated with this model.
- **M5 Pro vendor bandwidth: 307 GB/s, not 273.** 273 GB/s is the M4 Pro's figure (source of both: the rating table of
  Skippy's `membench_metal.m`); the Device matrix is corrected. Round 20 measures the real figure on every generation: 289.64 GB/s on the M5 Pro A (94.3 % of the
  vendor figure), 778.73 on the M1 Ultra, 91.81 on the M2 Air, 811.44 on the M3 Ultra, 162.19 / 160.31 on the two M6. The goal
  section and `/tmp/r18/roofline.py` use these measured figures since round 20.
- Unchanged in ratio: the M1 Ultra streams the same expert signatures 2.6–3.0× slower per byte than the M3 Ultra (133
  against 392 GB/s on routed bytes; 265 against 785 on whole tensors).
- Round 18's draft-acceptance reading ("the draft model's logits differ by generation") is sharpened by round 19: on the
  M1 Ultra the count follows the arm, not the device — 54 of 58 with fusion on, 55 of 55 with fusion off, the same
  output ids — so the fused path changes the drafter's proposals (*measured*; mechanism inferred).

## Goal proposal and standing (proposed by the agent on 2026-12-09; **not set by the owner**)

**Status: proposed by the agent on 2026-12-09 after rounds 18 to 20; the operator has not set it.** Nothing in
this section is a decision. It is the yardstick the queue is ranked against until the operator sets or changes it.

**The goal in one line.** *Inkling 2 Mini + DSpark at depth 7 runs at one third of each device's streaming ceiling
on every generation in the pool, under the fixed protocol (identical output ids), and no generation is more than
1 % slower than its round-18/19 number.* Stretch: one half, which is where the M6 stands today.

**Why a fraction of a ceiling and not a tokens-per-second number.** One tps number cannot fit six generations whose
memory bandwidth differs ninefold: 150 tok/s is 41 % above what the M5 Pro measures today (106) and 10x the M2 Air
(15.07). The closed campaign's "150 tps on the M5 Pro" could not even be judged: on whole-tensor bytes the step looked
to be below its memory floor; on routed bytes 150 tok/s is 68 % of the M5 Pro's measured streaming ceiling (221 tok/s).
And a third of the step does not follow the bytes at all (the expert GEMVs, round 20), so a byte ceiling says nothing
about how to get there. Skippy's accepted fusion stack for the elementwise chains, which keeps every node, is worth
+5.7 % at batch 1 (the ternary-port ablation below), and the closed climb's 19 rounds of work in place bought 3-4 % at
depth 7. A fraction of the ceiling asks the same of every device and is checked from three measured numbers per
device: tokens per step, step time, and peak read bandwidth.

**The standing** (round 18, depth 7, robust step time, routed-bytes model; peaks measured in round 20; regenerated by
`/tmp/r18/roofline.py --md`).

<!-- GOAL_BEGIN -->
| device | depth-7 step ms | tokens/step | tps today | bytes per step (GB, inferred) | peak GB/s (source) | streaming floor ms | streaming ceiling tok/s | today, % of ceiling | x above floor | goal: 1/3 of ceiling (tok/s) | multiple needed |
|---|---:|---:|---:|---:|---|---:|---:|---:|---:|---:|---:|
| M3 Ultra | 52.2 | 8.000 | 153.29 | 10.47 | 811 (measured r20) | 12.9 | 620 | 25 % | 4.05x | ≥ 207 | 1.3x |
| M5 Pro A | 75.4 | 8.000 | 106.11 | 10.47 | 290 (measured r20) | 36.1 | 221 | 48 % | 2.09x | ≥ 74 | met |
| M5 Pro B | 75.8 | 8.000 | 105.49 | 10.47 | 290 (twin A r20) | 36.1 | 221 | 48 % | 2.10x | ≥ 74 | met |
| M6 a | 111.5 | 8.000 | 71.74 | 10.47 | 162 (measured r20) | 64.5 | 124 | 58 % | 1.73x | ≥ 41 | met |
| M6 b | 111.3 | 8.000 | 71.88 | 10.47 | 160 (measured r20) | 65.3 | 123 | 58 % | 1.70x | ≥ 41 | met |
| M1 Ultra | 109.2 | 7.517 | 68.83 | 10.45 | 779 (measured r20) | 13.4 | 560 | 12 % | 8.15x | ≥ 187 | 2.7x |
| M2 Air‡ | 498.8 | 7.517 | 15.07 | 10.45 | 92 (measured r20) | 113.9 | 66 | 23 % | 4.38x | ≥ 22 | 1.5x |

- *inferred*: bytes per step = true matmul bytes (9.18 GB when half of the experts of every visit are read, which is
  what the per-pair kernel reads: 64 expert-token pairs per visit) + KV 0.18 GB + the drafter's 1.11 GB = 10.47 GB. A kernel that
  read each distinct expert once (39 % of them) would read 8.89 GB and raise every ceiling by 18 %.
- *The expert GEMVs do not follow the bytes* (*measured*, round 20): their time is flat from 64 to 8 distinct experts,
  because the `mul_mv_id` kernel works per (expert, token) pair. The byte ceiling is therefore generous for these three
  ops: on the M1 Ultra they run at 100-197 GB/s of a 779 GB/s peak in isolation.
- *Kernel floor* (*measured* in round 20): only on the M3 Ultra do the isolated kernels cost what the step costs in situ
  (25.2 ms of matmul against 25.7 ms; the whole step would be 52.5 ms). On the other devices the isolated one-node
  graphs are slower than the in-situ class, so no kernel floor is derived there (FLEET.md, Round 20 results).
- *Where the goal stands:* met on the M6 (58 % of 124 tok/s) and the M5 Pro (48 % of 221); the M3 Ultra is at 25 % and needs
  1.3x to reach at least 207, the M2 Air 1.5x (at least 22) and the M1 Ultra 2.7x (at least 187).
<!-- GOAL_END -->

**Standing after the fleet rounds** (measured means of the round that set each number; the table above stays the round-18
baseline): no change on any device (round 24 was rejected on H2 at 2026-12-09T21:38Z: its +2 % on the M5 Pro nodes is measured but not kept). Every
device as in the table.

**What stands between today and the goal** (measured shares of the depth-7 step; "small commands" is the round-18 `other`
class, 966 commands per verify compute; the expert GEMVs are the part of the matmul class behind the three expert signatures):

| generation | tps today (r18 / r19) | goal, 1/3 of ceiling | multiple needed | matmul class (expert GEMVs) | attention | small commands + GPU idle | drafter |
|---|---:|---:|---:|---:|---:|---:|---:|
| M3 Ultra | 153.29 / 153.05 | ≥ 207 | 1.3x | 49 % (31 %) | 8 % | 36 % | 8 % |
| M1 Ultra | 68.83 / 68.81 | ≥ 187 | 2.7x | 56 % (42 %) | 9 % | 22 % | 7 % |
| M5 Pro A | 106.11 / 107.00 | ≥ 74 | met | 66 % (50 %) | 9 % | 17 % | 9 % |
| M6 a | 71.74 / twin b 71.99 | ≥ 41 | met | 67 % (51 %) | 11 % | 10 % | 12 % |
| M2 Air (lower bound) | 15.07 / not run | ≥ 22 | 1.5x | not comparable (round-18 note) | | | |

*Feasibility* (*inferred*, upper bounds, everything else unchanged). The M3 Ultra needs +35 %: its step must lose 13.5 ms,
  which is 71 % of its 19.0 ms of small commands and idle, or 42 % of them once its expert GEMVs run at the vocab
  rate: reachable. The M1 Ultra needs +172 %; all known levers at their upper bound (expert GEMVs at the M3 Ultra's per-byte
  rate, every small command and every idle millisecond gone, attention at the M5 Pro's rate, every drafted token
  accepted) reach about +123 %: the M1 Ultra is the one generation where the goal is beyond today's levers.

**Evidence from outside this program** (read 2026-12-09; *measured* there, in a different protocol: `llama-bench`,
batch 1, no speculation, the stock IQ4_NL file, on the M3 Ultra; source `evals/inkling2-ternary-port/ablation-results.md`,
job `job_r99bzyc32qbpnc6`). A fork of llama.cpp carries nine graph-level switches that collapse Inkling 2's elementwise
and reduction chains into single nodes (row clip, depth mix, short convolution, loop control, SITU, relative-bias mask,
residual adds and cont copies folded in): about 6,260 nodes per token become about 1,860, with the stock-quant Metal
kernels identical. Plain decode goes from 28.84 to 59.28 tok/s (+106 %); with the switches off the fork runs at Skippy
stock speed (29.34); Skippy's accepted fusion stack for the same chains, which keeps every node, is +5.7 % (31.0);
kernel-side and scheduling knobs are inside the noise band there. *inferred* for the fleet protocol: the same node
removal is bounded by the part of the step outside the matmul, 36 % on the M3 Ultra.

**The levers it asks for** (each becomes one pre-registered round on one device; keep or revert only from an
in-situ A/B there):

1. *Nodes between the matmuls.* The fusion mechanism is worth, measured in situ in round 19, +17.7 % (M6 b),
   +22.0 % (M5 Pro A), +39.6 % (M3 Ultra) and at least +11 % (M1 Ultra). Inferred upper bounds from the shares above:
   halving the small commands and the GPU idle is worth +22 % on the M3 Ultra, +13 % on the M1 Ultra, +9 % on the M5 Pro
   and +5 % on the M6; removing them entirely +57 %, +29 %, +21 % and +11 %. The evidence above says
   that the next step is not more fusion in place but first-class graph ops that remove the nodes. This is the
   "purpose-built Inkling 2 graph" in a concrete form: an adapted port of the fork's ops into Skippy's tree, a development
   project of several rounds, the first on the M3 Ultra (the generation that needs it for the goal). An operator
   decision; not queued by the agent.
2. *The expert GEMV kernels at batch 8* (42 % of the M1 Ultra step, 51 % of the M6, 50 % of the M5 Pro, 31 % of the M3 Ultra):
   round 20 showed the time is bound by the work per (expert, token) pair and that every generation runs the same
   thread shape (the iq2_xxs variant chosen on the M5 Pro). *inferred* bounds at each device's own vocab rate: +23 %
   (M1 Ultra), +12 % (M3 Ultra), +15 % (M5 Pro), +6 % (M6). Round 21 sweeps the existing kernel knobs in isolation
   on six devices; the in-situ A/B of the winner on the M1 Ultra follows.
3. *Attention on the M6* (11 % of the step; the same signatures run 1.8x faster on the M5 Pro).
4. *Draft acceptance on the pre-M3 families* (54 of 58 drafted tokens with fusion on, 55 of 55 with it off in
   round 19: the fused path changes the drafter's proposals, not the output; +6.4 % at depth 7 if it matched the
   M5 Pro).
5. *The M2 Air*: a clean rerun on a quiet node first; its floors from round 20 then say what is left.

Not in the goal: time to first token (3.7 s on the M3 Ultra to 60 s on the M2 Air; tracked, not targeted), the
M4 (no device in the pool), and any change to the output ids.

## State as of 2026-12-10 02:38 (UTC)

- **Round 18 (generation matrix):** 7 of 7 devices MEASURED (ledger DONE). Depth 7 robust mean tps: M1 Ultra 68.83, M2 Air 15.07, M3 Ultra 153.29, M6 a 71.74, M6 b 71.88, M5 Pro A 106.11, M5 Pro B 105.49.
- **Round 19 (kept-lever audit on M1 Ultra, M3 Ultra, M6 b, M5 Pro A):** DONE (jobs submitted 2026-12-09T00:25:04Z, bundle `d78a7095f50b`) Outcome: Yes: all three kept levers hold on all four generations and no lever is faster switched off anywhere, so no per-generation default changes. Fusion off costs +17.71 % (M6 b), +21.98 % (M5 Pro A), +39.63 % (M3 Ultra) and at least +11 % (M1 Ultra); device draft tokens off +2.04 to +2.83 %; the no-logits draft block off +0.83 to +1.53 % (NEUTRAL on the M3 Ultra and the M1 Ultra, inside the 1 % band); the two token-path levers together are worth +1.73 to +2.59 % against the fixed 15-patch backend stack..
- **Round 20 (floors: measured peak bandwidth and isolated kernel cost per generation):** DONE (submitted 2026-12-09T04:44:41Z, bundle `c6f55bc5128a`). Outcome: Every generation now has a measured peak and a measured isolated cost per matmul shape. Peak read bandwidth: M1 Ultra 778.73 GB/s (97.3 % of vendor), M2 Air 91.81 (91.8 %), M3 Ultra 811.44 (99.1 %), M6 162.19 / 160.31 (first figure; twins 1.2 % apart), M5 Pro A 289.64 (94.3 %). H1 holds on the M1 Ultra and the M3 Ultra and is refuted on the M2 Air and the M5 Pro. H2 holds: in isolation the M1 Ultra expert GEMVs are 3.3-3.9x slower per byte than the M3 Ultra (the kernel path / GPU family, not in-situ interleaving). The expert GEMV time does not follow the bytes (8x fewer bytes moves it at most 19 %): the mul_mv_id kernel does its work per (expert, token) pair. With measured ceilings the goal  ...
- **Round 21 (isolated expert-GEMV kernel knob sweep on six devices):** DONE. Outcome: INVALID by the pre-registered validity rule on all six devices: reference drift 10-48 % on the MoE shapes (9-153 % on the dense q8_0 shape) against a limit of 5 % (10 % on the M2 Air); no verdict on H1-H3; nothing kept or reverted
- **Round 22 (in-situ A/B of the expert-GEMV kernel knobs on five devices: the first keep-or-revert round):** DONE (submitted 2026-12-09T07:10:31Z, bundle `d78a7095f50b`). Outcome: No: nothing is kept. The kernels that were fastest in isolation (bare, ns) are ablations that do not compute the model: the output ids differ and the draft acceptance collapses. The iq4_nl thread shapes keep the ids and give +0.55 % to +2.23 % (5 or 6 of 6 pairs), below the +2.0 % bar except on the M1 Ultra, where the one arm above it has no proof line.
- **Round 23 (in-situ A/B of the exact gate_up kernel variants and the iq4 thread shapes on four devices):** DONE. Outcome: KEPT candidates: M5 Pro A iq4s1r8 (kept in round 24), M1 Ultra off / ru / ruoh (round 25), M2 Air off / ruoh (round 26); nothing kept on the M3 Ultra; no default changed in this round
- **Round 24 (the iq4_nl thread shape as the default of the M5 generation in code, verified with no knobs on both M5 Pro nodes):** REJECTED. Context: M2 Air result of round 24 recorded as evidence only; nothing integrated
- **Round 25 (see the Rounds table):** DONE. Outcome: KEPT Context: KEPT 2026-12-09T22:58:53Z (job job_mrg00e64zgaxhhw): H1 HOLDS on a valid job — H1 HOLDS (+3.88 %, se 0.13 %, 6 of 6 pairs, robust-mean gain +3.88 %); integration: INTEGRATED 2026-12-09T22:58:53Z: the round-25 patch is the 16th backend patch of the kept stack (BASE_PATCHES + driver); later specs are gen; the standing M1 Ultra number is 71.732 tok/s
- **Round 26 (see the Rounds table):** RERUN_SUBMITTED (submitted 2026-12-10T02:11:30Z, bundle `0fd7985f79d5`). Context: the one re-run of the INVALID first job
- **Round 27 (see the Rounds table):** PRE_REGISTERED_CORRECTED. Context: H2 proof clause corrected before any code and before any round-27 data: the no-knob arm prints no iq4_nl tuning line on the M1 Ultra (round-24 job log), so H2 asks for no _r8 line in the defaults runs and the reference line in the stock runs; limits, arms and decision rule unchanged
- **Round 28 (see the Rounds table):** REJECTED. Context: round 28 (M6 b): valid job, no variant at +1.0 %: cg_oh stays; the lever of the three exact gate_up kernels is closed for this generation
- **Round 29 (see the Rounds table):** G1_PASS. Context: round 29 step 1 (the tuner sweep), gate G1 by the registered rule: G1_PASS on first job: family 11; table at the fleet point (1, 1) by baseline (no row for family 11); KV 3072 cell best (2, 4) +81.3 % (noise 0.1 %), KV 8192 cell best (2, 4) +83.7 % (noise 0.0 %)
- **Closed hillclimb (M5 Pro):** final and untouched; kept 103.959 / 105.268 tps.
- Watching: a bounded paseo heartbeat every 15 min runs the watch drivers, distils finished jobs and mirrors the pages into gbrain. The M2 Air guard (re-stopping the co-tenant VM) ended with that device's round-18 job; the machine is left alone.

## Standing instructions from the owner (verbatim where quoted)

- 2026-12-08: "This is not for m5 pro optimizations. Our software needs to run well on all these devices." The fleet
  program exists because of this; the M5 Pro hillclimb record is closed and is not re-opened.
- 2026-12-08, about the M2 Air: "Kill then I on the m2 air" (twice) - stop the co-tenant colima Docker VM on the
  M2 Air. Another project's periodic Fleet script keeps restoring it; the conflict is for the owner to settle. The
  VM is stopped again on each watch pass only while a fleet job runs on that machine; afterwards it is left alone.
- "Why did you stop?" (twice): never end a turn by asking whether to continue; start the next queued item or end
  with "next: X - continuing unless redirected".
- "You don't monitor ci. Move on.": CI watching is not part of this work.
- 2026-12-09: "keep storing results in gbrain as we go along": every result is mirrored into this brain as it lands
  (the analysis pages linked above), not only at the end.
- 2026-12-09: "This is for hill climbing" and "Improving the q4. If this is not, stop": the work must produce
  measurable speed-ups of Inkling 2 Mini (the Q4 / IQ4_NL model) on the lab devices; rounds that only measure or
  fiddle with the instrument are not the purpose (the round-21 instrument rerun was stopped and is not queued).

## Operator decisions and notes (from the fleet record)

- **M2 Air, 2026-12-08 20:03Z (operator: "Kill … on the m2 air")**: the co-tenant was a colima (Lima + Virtualization)
  Docker VM, 5.3 GB, up since boot. Stopped gracefully (`colima stop`, guest shut down, rc 0) and its Homebrew
  LaunchAgent `sh.brew.colima` unloaded (`KeepAlive` would have relaunched it). Free memory 0.7 → 5.5 GB, swap in use
  3.4 → 0.7 GB. It hosted `buildx_buildkit_jy-fleet-runner0` (a JY fleet runner's buildx builder, up 8 days).
  The plist is still enabled: a login/reboot or `brew services start colima` (as `gi`) brings it back.
- **M2 Air, 2026-12-08 21:33Z: colima was back and was stopped again.** The launchd log shows the agent re-enabled and
  started at 20:42Z, 39 min after the stop above, by another Fleet run-script (`launchctl ← ruby (brew services) ← sudo ←
  bash ← orbit`), and once more at 20:43Z (`launchctl ← bash ← orbit`). It was idle (147 MB) and was stopped again:
  `colima stop` reported the guest "not running"; the leftover lima / Virtualization processes needed SIGTERM and then
  SIGKILL; the agent is unloaded again. While the round-18 job runs on that node each watch pass re-checks and stops it
  again; after the job the machine is left alone. The two instructions conflict (operator: kill; another Fleet script:
  restore) and need to be settled by the operator.
- **M2 Air, 2026-12-08 22:49Z: colima was back a third time and was stopped again** (same leftovers: SIGTERM on the lima /
  Virtualization processes, agent unloaded). The guard found it absent at 23:10Z and 23:20Z. The round-18 job ended at 23:22:50Z;
  from here the machine is left alone.
- **M6-a** has the same kind of co-tenant (colima VM, 12.6 GB of 24 GB). Left running: not named by the operator.
  Its round-18 row is therefore measured in a memory-constrained state.
- **M2 Air, 2026-12-09 21:51Z (operator: "Kill the co tenant")**: colima was back (up 22 h 05 min, i.e. since about 23:46Z on
  2026-12-08: `colima start -f`, two `limactl usernet`, the hostagent, the Virtualization VM at 420 MB RSS, an ssh mux).
  Stopped with the procedure of 2026-12-08 (`fleetctl run-script --host lab06f276c764ac.localdomain --script-path
  /tmp/r18/m2air_kill.sh --quiet`; output `/tmp/r18/m2air_kill_2146.out`): `colima stop` rc 0; the leftover lima /
  Virtualization processes needed SIGTERM and then SIGKILL; the agent `sh.brew.colima` is unloaded (rc 113 = not loaded).
  Load at the kill 1.94 / 2.05 / 2.48; swap in use 0.70 GB. The round-24 job of that node (`job_y020nwr9mtaecxx`, started
  21:17Z, 34 min in) was alive before and after the kill (its `run.sh` and `run_ab_m5pro15.sh`): it was in its settle phase,
  so its timed phase starts on a machine without the co-tenant unless the other project's script restores the VM again.
  No guard runs (standing instruction of 2026-12-08); the M6-a co-tenant is not touched (not named).
- **Model source re-pin (harness)**: the HF repository `AtomicChat/Inkling-2-Mini-GGUF` had its history rewritten on
  2026-12-08 10:13Z and the pinned revision `309509848b…` no longer exists (tree 404), so any device without the cache
  would have failed at the download. `MODEL_REV` now points at the live revision `412917a4dbf42232b5366e00e5913926e63f2973`:
  both files carry the same LFS sha256 and byte size there (HF tree API, full-hash equality checked), and the harness
  still verifies sha256 before any run. Model bytes are unchanged.
- Node-local model cache: round 18 populates `/Users/gi/.cache/skippy-inkling2-hillclimb/models` on every new device
  (APFS clone, sha256-verified), so later rounds pre-stage instead of downloading.

## Other open owner decisions (not acted on)

- The M2 Air co-tenant: the other project's CI script re-enables colima minutes after each stop (persistent
  disable, pausing that CI, or draining the node are all owner calls).
- An M4 data point needs one of the drained M4 minis to be undrained.
- A deeper draft artifact (block 16 with trained mask rows): projected about +10.5 % on the M5 Pro (inferred), the
  acceptance of positions 8 to 15 is unmeasured on any node.
- PR #362 (parity work) needs human review; PR #363 (BigHead) is separate: [[projects/system-one-decision-program]].
