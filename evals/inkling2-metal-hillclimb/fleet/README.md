# Inkling 2 Mini fleet hill climb: record, tools and the kept stack

Measured campaign: make Skippy's vendored llama.cpp server run Inkling 2 Mini
faster on every Apple Silicon device in the lab, with every verdict taken by a
rule written before the job ran. The standing rule of the campaign: a number is
a measurement only when it comes from a job log.

- `RECOVERY-STATE.md`: the state file every pass reads first (jobs in flight, the
  plan, the pass log).
- `record/FLEET.md`: Part A holds the pre-registered rounds (question, candidate,
  arms, hypotheses, validity, decision rule, as written before any submit); Part B
  holds the close-outs. `record/ledger-fleet.jsonl` is the machine-readable trail
  (one JSON object per event, `note_utc` is the real write time).
- `record/results/*.json`: the reduction of one job log each (`tools/reduce.py`).
  `record/LAB-TABLE.md` is the per-device table (`tools/table.py`).
- `record/verdicts.json`, `record/decision-trail-m6-100tps.tsv`: the standing arm
  per device and the M6 100 tok/s decision trail.
- `job-logs/<job id>.log`: the raw evidence behind every result file.
- `tools/`: reduce, verdict, record, table and MLflow export tools. Each writes
  only with `--write`, reads back what it wrote, and never prints credentials.
- `bundles/8f4a1385f678/`: the kept stack as the lab jobs apply it. 21 patches on
  llama.cpp pin `5bacb7c8` (skippy rev `ebd048c8`, the round-27 bundle):
  the DSpark draft graph (`dspark-series`), the instrumentation, the metal fusions,
  the IQ2 expert GEMV kernel and its M1/M2 generation defaults, and the drafters.
  `run_ab_m5pro15.sh` is the A/B harness; the protocol is fixed (archive prompt,
  ctx 4096, `-np 1 -fa on`, KV q4_0, 64 greedy tokens, draft depth 7, 3 reps per
  run, interleaved arms, identical output ids required).
- `port-to-main/`: the port test of that stack onto main's pin (`918fe468`):
  `port_test.sh` applies the 21 patches in harness order on the prepared tree and
  `PORT-TEST.txt` / `PORT-CONFLICTS.txt` record the result.

- `bundles/e2416e016c21/`: the round-30 bundle: the fourteen campaign queue entries
  main lacks (byte-identical to `bc348d14`), the fourteen portable bundle patches,
  and `run_ab_sync.sh`, the harness that measures main as it stands (`old`) against
  main plus the ported work (`sync`).
- `port-to-main/`: the port test of that stack, twice. `port_test.sh` applies the 21
  patches in harness order on main's queue alone (`PORT-TEST.txt`,
  `PORT-CONFLICTS.txt`); `port_test_parity.sh` applies them on the campaign queue's
  tree (`PORT-TEST-PARITY.txt`).
- `bundles/b4c2f1b83a40/`: the round-29 step-2 bundle: the kept stack of
  `8f4a1385f678` with its candidate replaced by `dspark-favec-fleet-rows.patch`
  (one file, `ggml-metal-tuning.cpp`: the flash-attention vec row at the fleet
  point for GPU families 10 and 11, and a measurement switch for the A/B).
- `bundles/ea305f2f17bf/`: the round-31 bundle: the fourteen portable patches as the base and
  the seven ported graph-level patches as the candidate, with `run_ab_r31.sh`, the harness that
  measures the round-30 stack (`sync`) against the same plus the seven (`full`). See "Round 31"
  below.
- `bundles/717266a92ae1/`: the round-33 bundle: the harness and its collectors only, no patch. The job
  prepares main's queue and this branch's queue from its own checkout and measures the four cells of the
  PR table. See "Round 33" below.
- `bundles/0695fccd2497/`: the round-36 round-zero bundle: the round-30 files with only `run_ab_sync.sh` replaced - the
  same harness plus `INKLING2_WARMUP_MIN` (sustained decode load before the timed phase) and a `state` line before and
  after every run. No patch: the job is a NULL A/B that builds the M1 Ultra measurement. See "Round 36" below.
- `local-checks/`: the local build and correctness runs that gate a submit
  (`r29-local/`, `sync-local/`, `r31-local/gate/`, `r33-local/gate/`): the runner, its harness derivation
  and its logs. Local tokens per second never count.

## State of the port to main's pin (2026-12-10, corrected after the first test)

The kept stack is not yet a claimed gain in `llama_cpp/patches`. Every fleet number
stands on a queue main did not build: the fleet jobs ran skippy `ebd048c8` (llama.cpp
pin `5bacb7c8`), whose queue carries fourteen entries main lacks. The second commit
of this branch adds them, renumbered past main's queue (core `0089`-`0099`,
model_support `0033`-`0035`).

- On the campaign queue's own tree (pin `918fe468` + those fourteen entries,
  prepared tip `82835d3e`), 14 of the 21 bundle patches apply cleanly: `opprofile`,
  `fusionstats`, `chunking`, `unfused`, `classrun`, `fusion3d`, `widebin`, `ctltanh`,
  `relbias`, `mixtail`, `convstore`, `iq2kernel-cgoh`, `iq2xxs-m1-default`,
  `iq2xxs-m2-default` (`port-to-main/PORT-TEST-PARITY.txt`).
- `dspark-series` (20 conflict hunks), `slotorder` (13) and `widthlog` (1) conflict:
  upstream landed its own Inkling 2 DSpark support (`33aeb17f8`), rebuilt the Inkling 2
  graph with fewer ops in `mix()` and `control()` (`abca69200`) and the clip as
  `ggml_l2_norm` (`e683365a7`). The fleet's draft graph is a separate file,
  `src/models/inkling2-dspark.cpp`, against upstream's design.
- The four drafter patches (`devtokens`, `devtokens-default`, `nologits`,
  `nologits-default`) need that file, so they wait for the `dspark-series` port.
- Main's queue alone is not enough: on it only 9 patches apply, and `iq2kernel-cgoh`
  and the two defaults do not compile (`suffix_buf` in `mul_mv_id` comes from the
  `0098` tuning-knobs entry). That is why the fourteen entries come first.

Round 30 (`record/FLEET.md`, Part A) measures main as it stands against main plus
the fourteen entries and the fourteen portable patches, one job per device, by a rule
written before the jobs. The committed merged queue plus the bundle patches and
main's prepared tree plus the same entries applied by the harness give the identical
tree (`07e94090`; `tools/make_sync_bench.py` asserts it).

Round 30 - closed: six of six devices read by the rule as written, four decided on
valid jobs (verdicts of 2026-12-10T11:45:15Z and 20:50:27Z), two UNDECIDED
(2026-12-10T14:45:09Z and 15:46:24Z)
(`record/LAB-TABLE.md`, second block; `record/FLEET.md`, Part B):

| Device | main (tok/s) | main + ported (tok/s) | ported against main (paired mean, se, pairs) | Decision by the rule as written |
|---|---:|---:|---|---|
| M5 Pro A | 82.783 | 95.151 | +14.945 % (se 0.788 %, 6 of 6) | REVERT by the rule as written - on the standard-error clause alone; the ported set is PROPOSED for this generation by the operator's decision of 2026-12-10T20:12Z |
| M5 Pro B | 82.257 | 95.659 | +16.294 % (se 0.721 %, 6 of 6) | REVERT by the rule as written - on the standard-error clause alone; the ported set is PROPOSED for this generation by the operator's decision of 2026-12-10T20:12Z |
| M6 b | 57.574 | 61.848 | +7.425 % (se 0.060 %, 6 of 6) | KEPT |
| M3 Ultra | 106.904 | 132.262 | +23.721 % (se 0.139 %, 6 of 6) | KEPT |
| M2 Air | 15.853 | 15.330 | -2.960 % (se 2.652 %, 2 of 6) | UNDECIDED - the job and its one re-run are both invalid (the `main` arm's spread 20.33 % and 19.15 % against a limit of 12 %, on a node that did not settle); a lower bound, no main reference |
| M1 Ultra | 59.152 | 64.415 | +8.917 % (se 8.160 %, 5 of 6) | UNDECIDED - the job and its one re-run are both invalid (proof: the `main + ported` binary prints only one of the two tuning lines on the M1 generation; V4: a spread of 39 % in the `main` arm, then 45 % in the `main + ported` arm); no main reference |

Two facts for a reviewer. First, on the four valid jobs the ported set is faster than
main as it stands on every pair (the smallest pair is +12.97 %). The
REVERT label on the two M5 Pro nodes comes from the registered clause "standard error
at most 0.3 %", which an effect of 15-16 % does not meet; the label is recorded as the
rule gives it, and whether it is re-read is the operator's decision, not this branch's.
The operator answered on 2026-12-10T20:12Z: as the operator's own decision, not an outcome
of the rule, the ported set is proposed for the M5 Pro generation (GPU family 10), as it is
for the M6 b by its KEPT verdict. The REVERT labels stay in the record as the rule gives
them; `record/verdicts.json` carries the decision beside them (`operator_decision`), and
the main references stay the `main` means (82.783 and 82.257). Nothing was split or re-read.
Second, main is the slower base today: against the campaign's numbers on the old base
with its full stack (105.938, 105.453, 72.278 and 152.987 tok/s), main as it stands is
20-22 % slower on the first three and 30 % slower on the M3 Ultra, and main plus the
ported set is still 9-14 % slower. The pin itself and the
patches not ported yet are both candidates for that difference; neither is measured
separately. The M2 Air is UNDECIDED: its job and its one re-run are both invalid by
the rule (the `main` arm's spread 20.33 % and 19.15 % against a limit of 12 %, on a
node that did not settle in either); its means are a lower bound of a busy node and
establish no main reference. The M1 Ultra is UNDECIDED too
(2026-12-10T15:46:24Z): its job and its one re-run are both invalid on two counts.
Proof: the `main + ported` binary prints only one of the two tuning lines the rule
asks for - the second is printed only where the ported knobs select a non-default
thread shape, which the M1 generation does not, so the proof clause as registered
cannot be met on that generation. Spread: one run dipped in each job - 37.7 tok/s
against about 59 in the `main` arm of the first job (a spread of 39 %), then 40.4
against about 69 in the `main + ported` arm of the re-run (45 %) - the fifth pair
both times, on a node that had settled. Because the re-run fails on the spread alone,
the proof clause no longer changes the outcome; both facts are the operator's
(`record/FLEET.md`, Part B, 14:51:40Z and 15:46-15:47Z). For the record only, the two
invalid jobs read `main` 55.630 and 59.152, and `main + ported` 69.224 and 64.415
tok/s.
The M3 Ultra (2026-12-10T20:50:27Z) is KEPT: a valid job - arm spreads 0.70 % and
0.78 %, one ids value, the proof lines in all six `main + ported` runs - with `main`
106.904 and `main + ported` 132.262 tok/s, +23.721 % (se 0.139 %, 6 of 6 pairs); its
main reference on the new pin is the `main + ported` mean.

## Round 31 (six jobs submitted 2026-12-10T21:57Z; five devices KEPT 2026-12-10T22:53:56Z; the M2 Air UNDECIDED 2026-12-11T03:46:27Z; closed - measured at draft depth 7 only): the remaining port of the fleet's graph-level ops

The seven patches of the campaign's stack that do not apply on main's pin are ported onto the
round-30 tree and verified (`r31-local/` in the campaign workspace, branch `r31-port`, final tree
`7a8e2fde`; the rule is Part A "Round 31", registered 2026-12-10T20:30:15Z before any code). The
review of the port found a positional off-by-one in the campaign's own `dspark-devtokens` patch:
its initializer listed `backend_greedy` one slot ahead of the declaration order, so every campaign
number was measured with the draft's next-token rows masked and no greedy chain. The port keeps
those flags on the Inkling2 path (what was measured); the variant the comments describe is kept
aside and would need its own registration.

Six jobs were submitted once each at 2026-12-10T21:57Z, one per measurable device (M1 Ultra, M2
Air, M3 Ultra, M5 Pro A, M5 Pro B, M6 b), from `bundles/ea305f2f17bf/` at skippy rev `b47d9179`:
the fourteen portable patches are the base and the seven ported patches the candidate. The arms
are `sync` (the round-30 stack, source tree `07e94090`) and `full` (the same plus the seven, tree
`7a8e2fde`), run by `run_ab_r31.sh`. The registered local gate passed twice on the M5 Max
(`local-checks/r31-local/gate/`: both arms build and the binaries differ, one ids value in every
arm, the proof lines in the `full` server log only); local numbers never count. No job had ended
when this was written, so `record/` holds no round-31 measurement yet; the verdicts are taken by
the rule as written, per device, when the jobs end (`record/FLEET.md`, Part B,
2026-12-10T21:56:44Z and 22:00:56Z).

**The round is closed (Part B, 2026-12-10T22:53:56Z and 2026-12-11T03:46:27Z).** Read by the rule as written, per
device, at draft depth 7 (`full` against `sync`, paired, six pairs of six on each): KEPT on the M3 Ultra (+12.174 %,
se 0.295 %), the M1 Ultra (+7.986 %, se 0.132 %), the M5 Pro B (+5.454 %, se 0.138 %), the M5 Pro A (+5.435 %, se
0.186 %) and the M6 b (+4.664 %, se 0.11 %). UNDECIDED on the M2 Air: its job and its one re-run are both invalid
by the spread rule (the re-run's two arms spread 52.08 % and 49.13 % against a limit of 12 %, on a node that did
not settle; `record/FLEET.md`, Part B, 2026-12-11T03:46:27Z).

**On the no-speculation column this round measures nothing.** The seven ported patches are drafter-side: they change
the draft graph, which runs only with a draft, and both arms of the round ran at depth 7 only (as did both arms of
round 30). On 2026-12-11 the operator directed that the climb be decided on the no-speculation column; the seven
patches are not carried by this change, and the only no-speculation measurement in the record is the round-33 table
(main against this change).

## Round 33 (registered 2026-12-10T23:11:08Z; six jobs submitted 2026-12-10T23:14Z; four rows measured 2026-12-11T00:27Z; the M1 Ultra not measured 2026-12-11T01:49Z; the M2 Air measured 2026-12-11T02:19Z - five rows measured, one not measured; closed): the PR table bench, main against this change with and without speculation

The performance table of PR #404 has four cells per device: main without and with speculation, this change
without and with speculation. Only "main, with speculation" was measured before this round (round 30), and
the fourteen entries of this branch alone were never measured: round 30's "main + ported" arm also carried
fourteen bundle patches that are not part of the PR. Round 33 measures the fourteen entries alone. It is a
measurement: no hypothesis, no keep or revert decision (Part A "Round 33" of `record/FLEET.md`, registered
before any spec and before any submit; the harness, the local gate and the tools were built first, from
22:38Z, and the entry says so).

One job per measurable device (M1 Ultra, M2 Air, M3 Ultra, M5 Pro A, M5 Pro B, M6 b) builds both servers
from its own checkout of this branch: main's queue, derived from the checkout by removing the fourteen
entries (source tree `24461fae`), and this branch's queue as committed (tree `30f38176`). Four arms run
interleaved, six runs each: main with speculation, this change with speculation, this change without
speculation (target only), main without speculation. The harness applies no bundle patch and sets no
environment variable (`run_ab_prbench.sh`, the round-30 harness plus the two-tree build). The registered
local gate passed on the M5 Max (`local-checks/r33-local/gate/`: both trees as recorded, the binaries
differ, the same 64 tokens in all eight runs of both binaries at depth 0 and depth 7); local numbers never
count.

Six jobs were submitted once each at 2026-12-10T23:14:31-23:14:43Z, one per measurable device, from
`bundles/717266a92ae1/` at commit `ac10ed37` (the commit that carries the registration): M1 Ultra
`job_9fpnhm181ahda6b`, M2 Air `job_j5wwajpn9dnrb7t`, M3 Ultra `job_ftm24dads9qkv57`, M5 Pro A
`job_7ed8zgwwkw3vbhg`, M5 Pro B `job_brb8a6xpphjnaq6`, M6 b `job_e888x4dgeekxzb3`. No job had ended when
this was written, so `record/` holds no round-33 measurement yet; each job is read by the validity as
written (`tools/r33_report.py`) when it ends (`record/FLEET.md`, Part B).

**The rows (Part B 2026-12-11T00:27:46Z for four of them, 02:19:10Z for the M2 Air).** Five jobs ended between 00:02:30Z and
00:12:45Z; four are valid by the rule as written and fill their rows of the PR table; the M2 Air's job ended 02:09:43Z and is
valid with the label "lower bound (node busy)" (`tools/r33_report.py`, one job per row):

| Device (node) | main, no speculation | main, with speculation | this change, no speculation | this change, with speculation |
|---|---:|---:|---:|---:|
| M3 Ultra (macstudio-4f19n3) | 35.096 | 106.516 | 36.698 | 110.988 |
| M5 Pro A (macmini-g2hg9f) | 38.352 | 82.817 | 39.079 | 84.167 |
| M5 Pro B (macmini-hk732f) | 38.238 | 79.064 | 38.471 | 82.646 |
| M6 b (macmini-2x4jx1) | 30.490 | 57.282 | 30.803 | 57.658 |
| M2 Air (macbookair-jxgfd4) | 9.959 | 14.159 | 10.129 | 12.792 |

Paired repetition by repetition, this change reads +0.657 %, +1.631 %, +4.199 % and +4.728 % with speculation (M6 b, M5 Pro A, M3
Ultra, M5 Pro B) and +0.609 % to +4.564 % without. The M3 Ultra row carries the label "lower bound (node busy)": its settle
stopped waiting after 2410 s at a one-minute load of 2.01 against the limit of 1.5, so all four cells were measured under load
(interleaved, they compare with each other). On the M5 Pro B the node drifted in the last two repetitions, main more than this
change; the first three pairs read +1.4 % to +1.5 %, and the row keeps its measured mean by the rule as written.

**The M1 Ultra is not measured (Part B, 2026-12-11T01:49:40Z).** Its first job `job_9fpnhm181ahda6b` is INVALID by the rule as written
(V4: both cells with speculation scatter by more than 12 % as the node drifts down over the phase), and so is its one re-run
`job_p579depjn4t7w2z` (ended 01:37:47Z; the spreads of its four cells are 33.2 %, 32.0 %, 33.9 % and 10.8 % for main with
speculation, this change with, this change without, main without): on that node the decode rate falls over the timed phase in both jobs,
the settle and thermal records are clean, and no single run accounts for it. The row stays empty and the PR body states the reason;
never a second re-run. For the record only, not a table number: the re-run reads main 21.315 / 49.331, this change 21.753 / 46.201.

**The M2 Air, and the round is closed (Part B, 2026-12-11T02:19:10Z).** `job_j5wwajpn9dnrb7t` (ended 02:09:43Z) is valid with the label "lower
bound (node busy)": the settle stopped waiting after 2411 s at a one-minute load of 1.97 against the limit of 1.5, and the load was 1.82 at the
end of the timed phase; the four cells ran interleaved under it. Paired repetition by repetition, this change reads -9.631 % with speculation
(se 0.943 %, 0 of 6 pairs; the loss is larger than either cell's own spread, 7.0 % and 6.7 %) and +1.733 % without (se 0.707 %, 6 of 6;
smaller than the cells' spread). So the fourteen entries alone give, with speculation, +0.657 % to +4.728 % on the M6 b, the two M5 Pros and the M3
Ultra, and a loss on the M2 Air; without speculation +0.609 % to +4.564 % on all five measured devices. Round 33 is closed: five rows measured, the
M1 Ultra not measured. The loss on the M2 Air is flagged for a decision (a confirmation on a quiet node, or a bisect with the three switches the
branch carries, each a new registration); nothing further is submitted for round 33.

## Round 35 (registered 2026-12-11T05:18:29Z; the job submitted 2026-12-11T05:18:56Z and INVALID by V4; the re-run issued 2026-12-11T06:32:16Z, ended 2026-12-11T07:36:47Z and INVALID by V4 - NOT MEASURED a second time): the M1 Ultra row of PR #404

Operator word (2026-12-11): "fire off a jy job to get one". The M1 Ultra has no row in PR #404 because both jobs of round 33 for
it were INVALID by the spread rule. This round is a measurement: no hypothesis, no keep or revert decision. The rule is Part A
"Round 35" of `record/FLEET.md`.

- What is compared: round 33's job for the node under a new name - bundle `717266a92ae1`, one checkout at `ac10ed37` (its build
  inputs equal those of the PR head), main's queue against the review branch's queue (the fourteen entries); arms `old-d7` |
  `new-change-d7` | `new-change-d0` | `old-d0`. Only the name and the candidate label differ from the round-33 spec of the node.
- Validity: V1-V4 of round 33 as written, read by `r35_report.py`. One job; INVALID -> the rule's one re-run; invalid twice ->
  not measured again - the row stays empty and the operator is told. Nothing is relaxed to get a row.
- Job `job_ykyf72c7cfawh3p`, `skippy-inkling2-ab15-fleet-r35-m1ultra-717266a92ae1` (node `macstudio-2l0352`); result file
  `record/results/fleet-r35-m1ultra.json`.
- Known risk, measured: on this node the decode rate fell over the timed phase in both earlier jobs; the same job under the
  same rule can be invalid again.
- The first job `job_ykyf72c7cfawh3p` (ended 2026-12-11T06:21:10Z) is INVALID by V4: the spreads are 26.1 %, 45.4 %, 22.7 % and
  33.4 % against the 12 % limit, on clean records - the third job on this node with a falling decode rate. Its numbers are for
  the record only.
- The rule's one re-run `job_myqy4q571e5kbrb` (ended 2026-12-11T07:36:47Z; result file `record/results/fleet-r35-m1ultra-rerun.json`) is
  INVALID by V4 again: the spreads are 46.1 %, 33.4 %, 8.5 % and 26.8 % against the 12 % limit, on clean records (settle 1652 s,
  1-min load at the end 1.02), no dipped run to exclude. **NOT MEASURED a second time**: the row of PR #404 stays empty with its
  reason and no third job runs without the operator's word. For the record only: main 20.522 / 49.923, this change 23.864 /
  47.879 tok/s; paired gain depth 0 +21.043 % (se 13.273 %, 6 of 6), depth 7 -3.707 % (se 2.908 %, 1 of 6) - neither resolves.
- All four jobs run for this row (the two of round 33 and the two of round 35) are invalid by the spread rule on clean records; in
  each, the two cells with speculation are over the limit (the last run 15 % to 26 % below the first).

Tools: `r35_report.py` (the reading; self-test), `make_r35.py` (the spec, with its checks), `submit_r35.py` (one submit).

## Round 34 (registered 2026-12-11T04:59:47Z; climb round c1 KEPT 2026-12-11T14:33:51Z; the climb-branch commit flagged, not made; climb round c2 measured 2026-12-12T00:17:09Z; climb round c3 measured 2026-12-13T14:04:46Z, its hypothesis falsified; climb round c4 measured 2026-12-13T15:39:30Z, no candidate, the
id-path variant family closed): the M3 Ultra no-speculation climb, M3U-NS

Operator request (2026-12-11, with the hillclimb skill): "we should climb on the m3 ultra with TPS +50%". It is read on the
no-speculation column the directive of 2026-12-11 sets: decode tokens per second at depth 0 of the fixed protocol on
`macstudio-4f19n3`. The rule is Part A "Round 34" of `record/FLEET.md`; the trail is `record/decision-trail-m3ultra-nospec.tsv`.

- Baseline: the review branch at `c1d8ffcd` (main's pin + the fourteen entries) - the `old-d0` arm of every job, rebuilt in
  each one. Round zero is that arm of the first job; the same code has the prior reading 36.698 tok/s (round 33, a lower
  bound).
- Target (the operator's answers of 2026-12-11: "no speculation"; "M3 Ultra, this change, no speculation"): 100 tok/s in the
  cell "this change, no speculation" of the PR table on the M3 Ultra - the kept set's depth-0 decode rate (2.725 x the prior
  reading 36.698; arithmetic on a measured number). The +50 % of the opening request is the first milestone: it is reported and
  the climb continues to 100 tok/s or until the hypothesis space is exhausted. Part A "Round 34, addendum".
- Target, superseded in part (operator, 2026-12-11: "The hilclimb should include m1 ultra. Same % goal.", with the hillclimb skill's
  arguments "m1 ultra and m3 studio TPS target is 50%"; Part A "Round 34, second addendum", 2026-12-11T18:55:28Z): **the target is
  +50 % on round zero = 55.044 tok/s** (1.5 x 36.696). The climb stops when a KEPT round's paired gain resolves at +50 % or more
  against the baseline arm - report, and flag that the kept set needs its depth-0 qualification on the other five measurable devices
  before anything is proposed for PR #404 - and when its hypothesis space is exhausted. The 100 tok/s number is no longer a
  stopping condition; the "first milestone" wording above is the one of 14:33Z. Nothing already done changes: c1 is KEPT at
  +10.189 % and c2 is a profile round in flight. The M1 Ultra gets a climb of its own under the same target: Round 36, below.
- One hypothesis per round, stated in Part A before the round's spec. The candidate is always `c1d8ffcd` + the patches kept
  so far + the round's own patch, measured interleaved against the baseline arm in one job and decided at depth 0 only
  (KEPT / REVERT / NEUTRAL by the registered thresholds; different tokens reject the candidate). The with-speculation gain
  is reported with every round and never decided on.
- Round c1: the fourteen Metal-side bundle patches of the round-30 arm - the tree rounds 30 and 31 measured at depth 7 -
  against the fourteen queue entries alone. Prediction +15 % to +19 % (inferred). Job `job_c7w6qrgfxf5bk3q`,
  `skippy-inkling2-m3uns-c1-m3ultra-e2416e016c21` (the round-30 harness unchanged, `INKLING2_AB_D0=1`); result file
  `record/results/m3uns-c1-m3ultra-e2416e016c21.json`.
- Round c1 - RESULT (measured; the job ended 2026-12-11T14:17:31Z): **KEPT by the rule as written**. Depth 0: baseline
  (`old-d0`) 36.696 -> candidate (`new-metal-d0`) 40.432 tok/s, paired gain +10.189 % (se 0.599 %, limit 2.038 %; 6 of 6
  pairs; robust +10.183 % by the reading tool, +10.181 % in the result file) - 27.250 -> 24.733 ms per token. Depth 7,
  reported and never decided on: 111.037 -> 132.228 tok/s, paired gain +19.085 % (se 0.163 %). Spreads 0.5 / 0.8 / 2.4 /
  1.6 %; a clean settle; V1-V4 hold. The prediction (+15 % to +19 %) was too high by about a third.
- Round zero is fixed at 36.696 tok/s (the `old-d0` arm; the prior reading 36.698 agrees within 0.01 %). **The standing
  number is 40.432 tok/s** (this change, no speculation, M3 Ultra) = +10.189 % on round zero; the first milestone (55.044
  tok/s) and the target (100 tok/s = 2.473 x the standing number) are not reached.
- The commit of the kept set on the climb branch is FLAGGED to the operator, not made: the fourteen bundle patches are bare
  diffs and the patch queue takes `git am` mail entries, so the messages, the placement in the queue, the two
  server-instrumentation patches and the recipe identity file each need a choice (Part B "Round 34 c1 - the
  climb-branch commit is FLAGGED, not made", 2026-12-11T14:54:20Z). Answered 2026-12-13 (operator: "commit and push the 40 tok/s
  work while we wait and update the PR description table"): the set is committed as one commit `4f6d1159` on the branch
  `inkling2-m3uns-climb`, under `evals/inkling2-metal-hillclimb/climb/m3uns-c1/` (the fourteen patches byte-identical to the ones the
  job applied, plus a README and a MANIFEST with each sha256 and the tree `07e94090`), and PR #404's description carries a separate
  section with the climb's 36.696 -> 40.432 tok/s; the PR's own table and diff are unchanged. Turning the files into numbered queue
  entries is still a review decision, and the set is measured on the M3 Ultra only.
- Round c2 - a profile round, submitted 2026-12-11T15:08:11Z (Part A "Round 34, climb round c2", registered 15:00:03Z
  before the harness change): no A/B arm, no verdict; the standing number stays 40.432. Hypothesis (inferred): the token's
  time is mostly GPU execution of op classes running well below the bandwidth ceiling (serialized GPU execute time per
  compute at least 60 % of the un-instrumented token time). Job `job_yay05byk7p911yc`,
  `skippy-inkling2-m3uns-c2-m3ultra-e56817b4c437` (bundle `e56817b4c437` = the round-30 files with a harness that adds
  `INKLING2_SWEEP_EXTRA_DEPTH`, so the instrumented arms run at depth 0; the local gate `r34-local/gate` passed); six
  un-instrumented runs, then two per instrumented arm (`cls`: `SKIPPY_OPPROFILE=1 GGML_METAL_OP_PROFILE=1`; `pipe`:
  `SKIPPY_PIPELAT=1`).
- Round c2 - RESULT (measured; the job ended 2026-12-12T00:17:09Z, V1-V3 clean; a profile, no verdict - the standing number
  stays 40.432): T = 24.734 ms per token (40.430 tok/s over six un-instrumented runs, spread 2.126 pct), and the serialized GPU
  execute time per compute E = 29.439 ms = 1.190 x T, so the hypothesis HOLDS: the token is GPU-bound. Host encode K = 11.656 ms
  per compute (overlapped); pipe wake 24.651 + 0.297 from wake to the end. Per compute by class (exec ms, share, commands,
  nodes, MB, GB/s, ms above the bandwidth floor): other 11.971, 40.664 pct, 1112, 5652, 219.220, 18.35, 11.701; matmul 11.881,
  40.358 pct, 893, 1073, 16231.590, 1366.20, 0.000; recurrent 3.018, 10.252 pct; attention 1.793, 6.091 pct; kv_write 0.776,
  2.636 pct. Bounds (inferred; a cut of 25 / 50 / 100 pct of a class's exec time): other +13.8 / +31.9 / +93.8 pct tok/s, matmul
  +13.6 / +31.6 / +92.4, recurrent +3.1 / +6.5 / +13.9, attention +1.8 / +3.8 / +7.8, kv_write +0.8 / +1.6 / +3.2 - so reaching
  +50 pct needs both large classes cut at once, and matmul already runs at 1366 GB/s. An op-level read on the local host (an
  M5 Max, local times never count) shows what "other" is: 11473 nodes = 8342 fusion groups = 4264 GPU dispatches per token, 88.8
  per layer x 48, of which a dozen are large kernels and about 80 are tiny dependent dispatches (CONT, CONCAT, RMS_NORM, MUL,
  SCALE, SET_ROWS, small matmuls) - inferred: the step is bound by the number of small dependent dispatches, not by bandwidth.
- Round c3 - SUBMITTED 2026-12-13T07:45:44Z (Part A "Round 34, climb round c3", registered 2026-12-12T00:57:38Z): a second profile
  round, op-level, no A/B arm and no verdict; the standing number stays 40.432. Hypothesis (inferred): the SMALL groups of the
  node arm (under 1 MB of sources per launch) take at least 50 pct of that arm's serialized GPU time; falsified below 30 pct. The
  candidate binary is the c1 tree + one diagnostic patch `dspark-nodeprof.patch` - inactive unless `GGML_METAL_NODE_PROFILE` is
  set - which keeps, per node count and per group kind, the count, the summed and the maximum GPU time and the source bytes, and
  prints `NODEPROF_DUMP` plus one cumulative line per kind every 8 computes; the harness is the c2 harness plus a `NODEPROF`
  record. Job `job_2pn2ypxcs1wge4x`, `skippy-inkling2-m3uns-c3-m3ultra-e00741379c76` (bundle `e00741379c76` = the round-30 order
  + the diagnostic patch, 35 files); local gate `r34-local/gate-nodeprof` passed (rc=0, 11473 nodes / 8342 groups per compute,
  167 kinds, counts divide by the computes). The first diagnostic did not compile - C++ STL headers inside an Objective-C `.m`
  file - and was rebuilt in plain C; the reading tool `tools/m3uns_nodeprof.py` self-tests. Read with
  `tools/m3uns_nodeprof.py 3` when the job ends.
- Round c3 - RESULT (measured; the job started 2026-12-13T13:25:01Z after 339 minutes in the scheduler queue and ended
  14:04:46Z; a profile, no verdict - the standing number stays 40.432): **the hypothesis is FALSIFIED**. T = 24.792 ms per token
  = 40.335 tok/s over six un-instrumented runs (spread 1.344 pct; c1 read 24.733, so +0.24 pct drift only); the instrumented node
  arm ran at 6.985 tok/s (the diagnostic costs about 5.7x, which is why only shares are read). 182 computes of the 11473-node
  decode graph, 8342 fusion groups per compute of which **4078 dispatch no kernel**, 90.3 ms of raw command-buffer GPU time per
  compute. The split at the pre-registered 1 MB of sources per launch: the SMALL kinds (95 kinds, 3735 groups per compute) hold
  raw 25.736 ms = **28.5 pct** of the arm (corrected 1.11 ms = 21.7 pct), the LARGE kinds (12 kinds, 529 groups) 10.13 ms raw
  and 3.996 ms corrected. The registered bar was 50 pct with falsification below 30 pct, decided on the raw share - so the small
  groups are 88 pct of the kernelled groups by COUNT and a minority by TIME. The corrected column is an aid only: its c0 = 13.36 us
  per no-kernel command buffer prices the whole compute at 5.11 ms against an un-instrumented 24.79 ms, which contradicts c2's
  measured E = 1.190 x T (inferred: c0 is too aggressive under instrumentation) - no round is decided on it. Per-op raw/corrected
  ms and groups per compute: RESHAPE 24.111/1.307/1838, VIEW 23.267/1.922/1720, MUL_MAT 9.048/1.126/977, TRANSPOSE 4.830/0.126/376,
  MUL_MAT_ID 3.177/1.894/96, CONT 3.068/0/384, CPY 2.978/0/337, CONCAT 2.620/0/413, PERMUTE 2.261/0.337/144, FLASH_ATTN_EXT
  1.833/1.191/48, UNARY 1.662/0/193, RMS_NORM 1.604/0/303, ADD 1.354/0/344, MUL 1.284/0/224, FILL 1.072/0.427/49, SET_ROWS
  0.965/0/96, GET_ROWS 0.958/0.312/49, SCALE 0.913/0/197, SUB 0.797/0.156/48, SSM_CONV 0.797/0/192, SOFT_MAX 0.749/0/120,
  L2_NORM 0.665/0/144, PAD 0.312/0/48, CLAMP and LOG 0.004/0/1 each. The two bound that survive the calibration: MUL_MAT_ID
  iq2_xxs 1.274 ms per token (48 launches of 39.91 us) and FLASH_ATTN_EXT 1.191 ms (48 launches), i.e. about 1.0x the token each.
  Record: result file `record/results/m3uns-c3-m3ultra-e00741379c76.json` (written once, MLflow run `be8e03fd` - never export it
  again); Part B 2026-12-13T14:18:06Z; ledger line 194. Two reading-tool fixes, disclosed before the write: the tool's V2 carried
  a window clause the registration does not contain (it would have spent the round's one re-run on a check never registered), and
  the MLflow exporter assumed c2's dict `node`.
- Round c4 - RESULT (measured; the job started 2026-12-13T15:01:40Z after 13 minutes in the queue and ended 15:39:30Z, succeeded):
  the depth-0 sweep of the iq2_xxs id-path variant family, run on the **unchanged c1 binary** - nine `GGML_METAL_IQ2XXS_MV` arms x 2
  runs against the plain `cg_oh` arm x 6 runs, one environment knob, no new patch and no harness change. The plain arm: mean 40.34
  tok/s, T 24.789 ms (drift +0.23 pct). **NO CANDIDATE**: the best variant, `g64m_oh`, is +0.086 pct (and 5.82 pct spread between its
  own two runs) against the registered 1.0 pct bar; `ru_oh` -0.314, `off` -0.681, `r8` -1.421, `rm_oh` -3.250, `f4c_oh` -3.999,
  `v1` -15.387, `f16c_bal` -16.285, `mk_bal` -20.765. Every arm printed its own firing proof; none fell back. So the id-path
  variant family is **closed** - the kernel shape is not what limits those 48 launches - and the climb moves to the second bound of
  the c3 table. Records: `record/results/m3uns-c4-m3ultra-e56817b4c437.json` (written once), MLflow run `591a4124`, Part B, trail row
  c4 measured, ledger line 200; two reader fixes disclosed before the write (every run of an arm, never a subset; the `off` arm's
  shorter proof line).
- Round c5 - RESULT: ENDED 2026-12-13T17:04:00Z, **INVALID AS REGISTERED** (a defect disclosed at 16:40Z, before the read). The job
  `job_0f2wvzv9bzhr3e6` ran the four arms - plain, `ne1` (Q=1, NE=1), `ne2` (1,2) and the control `ne4` (1,4) - one binary and one env leaf
  apart, 13 runs in 31.5 minutes; V1 holds (`ab rc=0`, `done (failed arms: 0)`, no FATAL) but V2 fails: the spec's inline proof dump, inherited
  from the c4 spec, greps only `IQ2XXS_MV_TUNING|MUL_MV_ID_TUNING`, so the log carries 0 `FA_VEC_PICK` lines and the registered clause "each arm
  prints its own resolved configuration" cannot be satisfied. **Measured, evidence only**: plain arm six runs mean 40.151 tok/s (spread 1.159 pct,
  T 24.906 ms, +0.699 pct drift against c1), `ne1` 39.536 = -1.532 pct, `ne2` 39.499 = -1.623 pct, control `ne4` 40.310 = +0.396 pct (inside
  the registered +-1.0 pct band and inside the plain arm's own spread); warm-up at depth 7 = 132.76 tok/s; settle 1503 s. The hypothesis is NOT
  READ, and the round's one `jy rerun` was not spent because a rerun re-uses the immutable spec and would fail V2 identically. The ordering is what
  a falsified hypothesis would look like (both untested configurations 1.5-1.6 pct slower, the control equal - the same shape the local gate
  showed), but without the job's own line an arm that fell back to the table is indistinguishable from a slow configuration. Decision with the
  operator: (a) NOT MEASURED under the registration, the table carried as evidence only, and a c5b registered afresh with the dump widened to
  `FA_VEC_PICK`; or (b) the table with the gate's proof standing in, which the registration does not allow. Standing stays 40.432 tok/s at depth 0.
  Records: `record/FLEET.md` Part B 2026-12-13T17:16:32Z, trail row 18, ledger line 208. Two reader fixes disclosed before the write: the
  renderer looked rows up only among the fired arms (a not-fired arm crashed it) and the control was reported out of band when in fact only its
  proof line was missing.
- Round c5b - REGISTERED 2026-12-13T19:28Z on the operator's word "Rerun it", SUBMITTED ONCE 19:30:05Z: the same question re-registered
  with the proof line in the job log, nothing else changed. `job_cc3nmk01cea1gjc` (`skippy-inkling2-m3uns-c5b-m3ultra-8e12995bd9f6`) reuses
  the c5 bundle `8e12995bd9f6` byte for byte (the fourteen patches plus `dspark-favec-knob.patch` last, the c2 harness - no new patch, no harness
  change), candidate tree `dbabaffccd08` on rev `c1d8ffcd`; the hypothesis is restated, not stacked (both untested configurations lift their arm
  by >= 1.0 pct), and the arms, bar and bound are c5's. Exactly four spec leaves differ from the c5 spec - name, `runtime.command`,
  `env.INKLING2_CANDIDATE`, `flags.candidate` - and the command is one line different: its proof `grep` now dumps `FA_VEC_PICK` beside the two
  c4 patterns (`bash -n` clean). No new gate, because no code and no harness changed; the EXPECT row `5b`, the maker's four-leaf assertion and
  a maker check on WHICH proof lines the command dumps are the guards the c5 defect earned. The reading tool `tools/m3uns_fasweep.py 5b`
  reports the four arms with their own `FA_VEC_PICK` lines, the `ne4` control band and the 1.0 pct hypothesis line. Nothing is decided until the
  job ends; a rerun can close the gap this time if the proof lines are missing again. Standing stays 40.432 tok/s at depth 0.
- Round c5b - RESULT: **MEASURED, NO CANDIDATE - the FA vec decode-configuration family is CLOSED.** `job_cc3nmk01cea1gjc` ended
  2026-12-13T20:16:44Z succeeded after 46.6 minutes. V1 ok; V2 ok - the log's 13 `KNOBPROOF tag=<run>` lines carry `FA_VEC_PICK` for every run,
  with **family=9 dtype=2 (q4_0) dk=dv=128** measured on this device (until now that shape was inferred from another GPU family's gate), the plain
  arm `src=table cfg=1,4` at the decode keys `(1,0)` and `(2,0)`, and each knob arm its own `src=knob` configuration at `(0,0)`, `(1,0)`, `(2,0)`,
  so no arm can be a fallback; V3 reported. Plain arm six runs mean **40.076 tok/s**, spread 0.879 pct, T 24.953 ms (+0.889 pct drift); `ne1`
  (1,1) **-0.991 pct**, `ne2` (1,2) **-1.525 pct**, control `ne4` (1,4) +0.395 pct inside the +-1.0 pct band. Neither arm clears the +1.0 pct bar:
  the pooled table row `{1,4}` is the fastest legal decode configuration for this kernel here, and the table's bypass to `{1,1}` in KV bucket 0
  means forcing a single configuration across every bucket can only cost time (inferred from the proof lines and the deltas). The settle hit its
  cap at 2412 s with the 1-min load at 1.89 (over the 1.5 limit) and the load at the end of the timed phase was 1.02 - disclosed at 20:15Z, before
  the read; V3 as written only requires the settle and load to be reported, so the round is valid and the busier node is carried as a caveat.
  **Two reader faults, disclosed before the write:** `tools/m3uns_fasweep.py` accepted only the `GATE_LINE` or bare proof prefixes while the dump
  writes `KNOBPROOF tag=<run>`, and it read one pick per line while the dump puts a run's six keys on one line joined by `;`. Both fixed, and a
  new self-test case builds the real format (7 cases). Records: `record/results/m3uns-c5b-m3ultra-8e12995bd9f6.json` (written once 20:33:26Z),
  MLflow `446c6ce2` (25 metrics, logged once; a first invocation planned 0 runs for want of the exporter's `m3uns-fasweep` branch - no run was
  created), Part B 20:34:41Z, trail row 20, ledger line 212. Standing stays 40.432 tok/s at depth 0; the next bound is the `q6_K` lm_head
  `MUL_MAT` (0.477 ms per token, already ~776 GB/s), so c6 must be about bytes moved or overlap, not kernel efficiency.
- A kept round becomes one commit on a climb branch of its own. Nothing of the climb enters this branch's code or PR #404
  without the operator's word, and the kept set is measured at depth 0 on the other five measurable devices first.

Tools: `m3uns_report.py` (the rule as written; self-test), `make_m3uns_c1.py`, `make_m3uns_c2.py`, `make_m3uns_c3.py`,
`make_m3uns_c4.py`, `make_m3uns_c5.py` and `make_m3uns_c5b.py` (the specs, with their checks), `submit_m3uns.py` (one submit per round; the EXPECT
rows of rounds 1-5 and 5b - the round label is generalised so a re-registration needs no second tool), `c2_harness.py` (derives the c2 harness from the round-30 one), `nodeprof_harness.py` (derives the c3
harness), `m3uns_profile.py` (reads the c2 job log), `m3uns_nodeprof.py` (reads the c3 job log; self-test),
`m3uns_varsweep.py` (reads the c4 job log; self-test), `m3uns_fasweep.py` (reads the c5 and c5b job logs, round label as its argument: the four arms, the
`FA_VEC_PICK` proof per (cfg, src), the control check and the 1.0 pct hypothesis line; self-test) and `fix_nodeprof.py`
(rebuilds the diagnostic in plain C).

## Round 34 c6 (registered 2026-12-13T21:18Z, before its spec and before any submit): the **dispatch class** - the per-token command count of the `other` class, not another kernel shape. Round c4 closed the `iq2_xxs` id-path variants and round c5b closed the FA vec decode configurations; the next single-op row, the `q6_K` lm_head `MUL_MAT` (`ne=201024,1,1,1`, c3 rank **6**, 0.477 ms per token), runs at **775.6 GB/s** against this node's measured **811.44 GB/s** ceiling - 95.6 pct - so perfect kernel work there is worth 0.08 pct of T and the round is not spent on it. The time is in c2's classes: `other` **11.971 ms** per compute (40.7 pct of E) moving only 219.22 MB at **18.35 GB/s** with 1112 commands and 5652 nodes and 6.032 ms of encode, i.e. **11.701 ms of headroom**; `matmul` 11.881 ms at an effective 1366 GB/s (at or over the ceiling, headroom 0); `recurrent` 3.018 ms at 6.4 GB/s; `attention` 1.793 ms at 77 GB/s. Hypothesis (inferred): that class is per-command latency, not bytes, so fusing the remaining elementwise chains and collapsing the noop VIEW/RESHAPE/PERMUTE chains lifts depth-0 tokens/s by >= 1.0 pct - a 10 pct cut of the class is 1.197 ms = +4.8 pct of T. Candidate = the c1 tree plus one patch, arms `old-d7`/`new-c6-d7`/`new-c6-d0`/`old-d0`, the climb's decision rule unchanged; the patch must print its own command-count reduction so an unfired arm is visible. A NEUTRAL outcome closes the class-level path too and brings the climb to its registered stop condition.
**Built, gated and submitted once 2026-12-13T23:21:02Z** (`job_bqqv0nm5gjvdptf`, queued at 23:28Z); **MEASURED AND KEPT 2026-12-14T04:46:37Z: +4.972 pct at depth 0 - the standing number is 42.253 tok/s** - the two bullets below.

- c6 BUILT, GATED AND SUBMITTED ONCE (the fleet-watch-42 22:00Z pass; written 2026-12-13T23:35:17Z): the patch `dspark-c6-dispatch.patch`
  (sha256 `3a7766a38219...`, ten files, carried LAST after the fourteen) puts three dormant Metal fusions behind ONE switch
  `GGML_METAL_C6_DISPATCH` - `CONV_STORE_PLAIN` {CONCAT, VIEW, VIEW, CPY, SSM_CONV}, `L2_SCALE` {L2_NORM, SCALE} and
  `MUL_L2_SCALE` {MUL, L2_NORM, SCALE} - and prints a `C6PROOF` line once per process; unset, the build dispatches as the kept
  tree. MEASURED on the gate host (an M5 Max; counts only, no tokens/s): 4197 -> 3577 dispatches per decode compute (620 fewer =
  14.8 pct; 336 c6 groups removing 608), ids `280359ac9279c7e0` with the switch off and on. The kept set's own `CONV_STORE`,
  `MIX_PREP` and `MIX_TAIL` patterns fire 0 times in this graph (the builder's shapes changed). The first fused clip encoder
  read its strides from `ne` instead of `nb` (ids `bd64f064718c5d61`): found by the ids line and fixed before the gate; a
  barrier-less two-dispatch passthrough of the same grouping was not even reproducible, so a fused group stays one dispatch.
  The addendum (Part A, 2026-12-13T23:18:11Z, BEFORE the spec) fixed the patch, the arms and the proof rule: ONE candidate
  binary, variants `kept` and `c6`; per repetition `old-d7` | `new-kept-d7` | `new-kept-d0` | `new-c6-d7` | `new-c6-d0` |
  `old-d0`, six repetitions (36 timed records); decision `new-c6-d0` vs `new-kept-d0`; exactly one `C6PROOF` line per
  `new-c6-d0` run and none in any other run, or the job is INVALID. Local gate `r34-local/gate-c6` PASSED
  2026-12-13T23:14:54Z-23:16:49Z (failed arms 0, the ids line in all eight runs). Job `job_bqqv0nm5gjvdptf`, bundle
  `1f27d40bb9c0`, candidate tree `4c065d3a63d6` on `c1d8ffcd`; reading tool `tools/m3uns_dispatch.py` self-tested before the read. Prediction (inferred from
  the counts): about +7 to +17 pct - the job decides; standing 40.432 tok/s until it does.
- c6 MEASURED AND KEPT (the fleet-watch-44 04:45Z pass; written 2026-12-14T05:02:06Z): `job_bqqv0nm5gjvdptf` ran 2026-12-14T03:47:28Z-04:36:40Z on
  `macstudio-4f19n3` (266 minutes in the queue behind another workstream's older jobs - read-only, nothing touched; 49.2 minutes of run;
  one CI macOS build co-ran on the node - not touched). Depth-0 means old 36.754 | kept 40.253 | c6 **42.253** tok/s. Decision `new-c6-d0` vs
  `new-kept-d0`, paired per repetition: **+4.972 pct** (pairs 4.917, 5.159, 6.013, 4.174, 4.718, 4.852; se 0.247, limit 0.994; 6 of 6 pairs in favour; robust 4.97 pct) -> KEPT
  by the rule as written. References: c6 vs old-d0 +14.965 pct; kept vs old-d0 (the round-zero drift) +9.521 pct; depth 7 with speculation
  +1.324 pct, reported only. Against round zero (36.696) the standing number is **42.253 tok/s = +15.143 pct**; the target +50 pct = 55.044
  is NOT reached. Proof: one `C6PROOF` line in each of the six `new-c6-d0` runs and none in any other run; per decode step 3577
  dispatches, 336 c6 groups eliding 608 of 11473 nodes (45 command buffers). V1-V4 ok (ids `280359ac9279c7e0` in all six arms; settle
  1988 s, load 1.2 at the end; spreads old-d7 0.7, kept-d7 0.5, kept-d0 1.7, c6-d7 0.7, c6-d0 1.3, old-d0 1.0 pct, none excluded). The prediction (+7 to +17 pct) was not met in magnitude (INFERRED: the
  608 elided nodes are 5.3 pct of the graph; a dispatch count is not the whole of the `other` class's time). Result file
  `record/results/m3uns-c6-m3ultra-1f27d40bb9c0.json`; MLflow run `6dc463b49ef5480f99ea9c0b1e6a4970`. ONE commit on the climb branch
  after the verdict: `bf87613f` on `inkling2-m3uns-climb`, on top of the kept set's `4f6d1159` - the patch as measured (sha256
  `3a7766a38219...`), a `MANIFEST.json` and a `README.md` under `evals/inkling2-metal-hillclimb/climb/m3uns-c6/`. The kept state is the
  kept set + this patch with `GGML_METAL_C6_DISPATCH` set. Nothing is merged into PR #404.
- c7 registered 2026-12-14T06:34:27Z, reprioritized on the operator's word of 10:54Z (the unrun first submission `job_tg9yhm7n38v4nr2`
  cancelled 11:01:53Z with 0 runs; the same spec at priority 55), MEASURED AND REVERTED (the fleet-watch-47 12:00Z pass; written 2026-12-14T12:19:04Z): the tail of
  the residual-query `mix()` in ONE dispatch behind ONE switch `GGML_METAL_C7_MIX` (`dspark-c7-mix.patch`, sha256 `1b5863bb...`, carried last after
  the c6 patch). Job `job_m82zfz49dvmrh3v`, bundle `5e0f86e6a4a8`, candidate tree `9c80e81cb443` on `c1d8ffcd`; ran 2026-12-14T11:20:43Z-2026-12-14T12:02:06Z on `macstudio-4f19n3` (41.4 minutes; one
  CI macOS build co-ran on the node - not touched). Depth-0 means old 36.759 | kept 42.328 | c7 **35.858** tok/s. Decision `new-c7-d0` vs `new-kept-d0`, paired
  per repetition: **-15.282 pct** (pairs -14.912, -15.690, -14.227, -15.437, -15.688, -15.740; se 0.246; 0 of 6 pairs in favour; robust -15.285 pct) -> REVERT by the rule as written (a measured loss at depth 0):
  nothing kept, no commit. References: c7 vs old-d0 -2.449 pct; kept vs old-d0 15.153 pct (the c6 round measured 15.143 - no drift); depth 7 0.039 pct, reported
  only. Proof: one `C7PROOF` line in each of the six `new-c7-d0` runs and none in any other run; per decode step 3217 dispatches against 3579 in the kept
  runs (120 residual-query groups eliding 360 nodes). The registered bound (+1.875 to +2.885 pct, inferred) was wrong in sign: 362 fewer dispatches and
  a 15.3 pct slower step - a dispatch count is not the lever by itself (INFERRED, not measured: the fused kernel, or the overlap of the step's
  dispatch classes). V1-V4 ok (ids `280359ac9279c7e0` in all six arms; settle 1637 s; load at end 2.16 with the CI build co-ran, records not clean;
  spreads old-d7 0.7, kept-d7 0.7, kept-d0 1.3, c7-d7 0.9, c7-d0 0.9, old-d0 1.2 pct, none excluded). Reading-tool note: the first reading was INVALID on one V1 item because the reader matched the c7 switch as
  `env GGML_METAL_C7_MIX=1` where the harness prints `env` once per list; fixed in `tools/m3uns_c7.py` (a switch is a whole item; selftest 41 -> 43),
  the same log re-read valid, no re-run. Result file `record/results/m3uns-c7-m3ultra-5e0f86e6a4a8.json`; MLflow run `b597d9a9786c46328a9dec69f53119c4`. The standing number stays **42.253 tok/s = +15.143 pct**
  over round zero (36.696); the target 55.044 is NOT reached. The same candidate is measured on the M6 b by Round 37 (`job_zfy3pf72mpxth77`,
  recorded only). Nothing is merged into PR #404.
- c8 registered 2026-12-14T14:18:11Z (ADDENDUM 15:16:22Z; the local gate measured the proof counts a1=117 a2=24 and 101 fewer
  dispatches per decode step; bound +0.53 pct INFERRED conservative, below the bar: a measurement that decides), MEASURED AND NEUTRAL (written 2026-12-14T18:00:46Z):
  the layout class behind ONE switch `INKLING2_C8_LAYOUT` (`dspark-c8-layout.patch`, sha256 `78f70838e874...`, carried last after the c6
  patch): the channel-major tail of the residual query `mix()` (ONE `mul_mat`) and a conditional `cont` of the attention slices. Job `job_ac1hns9zk1wgb2w`,
  bundle `a09550286976`, candidate tree `357bd5cef17d`; queued 2026-12-14T15:25:35Z-16:48:02Z (82 min 27 s), ran 2026-12-14T16:48:02Z-2026-12-14T17:40:48Z on `macstudio-4f19n3`
  (52.8 minutes). Depth-0 means old 36.682 | kept 42.186 | c8 **42.587** tok/s. Decision `new-c8-d0` vs `new-kept-d0`, paired per repetition: **0.954 pct**
  (pairs 0.211, 1.429, 0.138, 1.307, 0.917, 1.723; se 0.268; 6 of 6 pairs in favour; robust 0.951 pct) -> NEUTRAL by the rule as written: nothing kept, no commit - THE DISPATCH CLASS IS
  CLOSED. References: c8 vs old-d0 16.097 pct; kept vs old-d0 15.003 pct (the c6 round measured 15.143 - no drift); depth 7 0.55 pct, reported only.
  Proof: the one rule line `C8PROOF a1=117 a2=24 n_tokens=1` in each of the six `new-c8-d0` runs and nowhere else; per decode step 3476
  dispatches against 3577 in the kept runs (101 fewer; nodes 11370 against 11473). FEWER DISPATCHES IS NOT A GAIN, measured twice on this node (c7: 362
  fewer, -15.282 pct; c8: 101 fewer, 0.954 pct). V1-V4 ok (ids `280359ac9279c7e0` in all six arms; settle 2277 s; load at end 0.99; spreads old-d7 0.6, kept-d7 0.5, kept-d0 1.4, c8-d7 0.5, c8-d0 0.7, old-d0 0.4 pct,
  none excluded). Result file `record/results/m3uns-c8-m3ultra-a09550286976.json`; MLflow run `48a6dda2efa243c2a2411228e487eef9`. The standing number stays **42.253 tok/s = +15.143 pct** over round zero
  (36.696); the target 55.044 is NOT reached (it needs 30.3 pct more). The M6 b gets no c8 port (its next round was sensible only if c8 were
  KEPT here). The climb report follows; the only remaining lever is fewer bytes (a model-file precision change the registration does not
  authorize). The kept set needs its depth-0 qualification on the other five measurable devices before anything is proposed for PR #404.
  Nothing is merged into PR #404.
- c9 (run as c9b) closed 2026-12-14T21:05:26Z (`job_sf2sxb77wa4qy92`): NO CANDIDATE. The dispatch-mechanics class - sixteen Metal
  environment knobs of the encode and dispatch path, each in its own arm on the kept state, depth 0, no patch - plain arm 42.07 tok/s
  over 6 runs, best knob arm nmm1024 +0.909 pct (bar +1.0 pct). The class is CLOSED. Result file
  `record/results/m3uns-c9b-m3ultra-a09550286976.json`. (The first c9 job `job_y2tt5mp9zqv3mjh` ran the c8 configuration by a spec
  defect, was cancelled and is history, never read as a measurement.)
- c10 closed 2026-12-14T22:30:01Z (`job_705gy1jekkym55v`): NO CANDIDATE. The backend default optimization passes, each disabled in
  one arm on the kept state (no patch): plain arm 42.38 tok/s over 6 runs; fusion table off -25.041 pct, graph optimizer off -12.885 pct,
  bf16 path off -0.083 pct; the control -0.692 pct. Every default pass earns its place at depth 0; the class is CLOSED. Result file
  `record/results/m3uns-c10-m3ultra-a09550286976.json`; MLflow run `3d3ee845f1e74b4cb9df3af1a7f054a1`.
- The last two Metal environment knobs were closed WITHOUT a job (Part B, 22:48Z): `GGML_METAL_MUL_MV_ID_NSG/NR0/SEL` by its measured
  c3 bound (the whole kind 0.216 ms per token = 0.87 pct of the step, under the bar even for a free kernel) and
  `GGML_METAL_IQ2XXS_MV_PAD` by source reading (a residency probe that adds work to no kernel). Every environment knob of the Metal
  backend is thereby swept, bounded under the bar, or unable to gain.
- c11 registered 2026-12-14T23:04:19Z (a PROFILE round, no patch, no verdict): where the encode time of a decode step goes - the
  c2 profile gives E 29.439 ms of encode against K 11.656 ms of raw kernel time per step. Three host call-stack samples of the server
  (the macOS `sample` tool) during plain-arm decodes, bucketed by leaf symbol; hypothesis: at least 50 pct of the non-idle samples are
  in the backend's own per-node code. `job_pyh6qyqe5h000dw` submitted once at 23:35:03Z, ended SUCCEEDED 2026-12-15T00:31:09Z: **INVALID** - the watcher took zero
  samples (the harness complete, `ab rc=0`; a tool defect: the trigger never fired, cause not isolated; `/slots` is unconditional in
  the server source). Read once with `tools/m3uns_c11.py 11 --write`: plain arm 43.07 tok/s (1.636 pct above c10, outside the band),
  control -1.344 pct out of band; nothing written. The ONE repeat is the **corrected spec c11b** (ADDENDUM 3; never `jy rerun` of
  the identical command): `job_0wv91q3gjnma7ja` submitted once 2026-12-15T01:06:01Z, running since 01:12:39Z - the watcher now polls
  `/slots` with curl, triggers in decode only, finds the pid by process tree, exits on a done marker and logs `WATCH` diagnostics.
  The standing number
  stays **42.253 tok/s = +15.143 pct** over round zero (36.696); the target 55.044 is NOT reached. The climb continues by the
  operator's word (2026-12-14T19:03Z) with the patch classes: the iq2_xxs MoE expert kernel, FLASH_ATTN_EXT at depth 0, the host
  side of the step. The "only remaining lever is fewer bytes" sentence above is thereby superseded.
  **c11b closed INVALID too (read once 2026-12-15T01:53Z)**: `job_0wv91q3gjnma7ja` ended SUCCEEDED 2026-12-15T01:48:04Z with zero samples over 8251 `/slots` polls (`WATCH SLOTS-FIRST` = the 503 "Loading model" body, `WATCHER DONE samples=0 polls=8251 done=yes`, no `FIRST DECODE SEEN` line; the decode-time body is unknown - only the first body is logged); plain arm 42.43 tok/s over 6 runs, control +0.542 pct in band; P1 FAIL only; nothing written. **c11 is NOT MEASURED** (invalid twice; closed, never re-run): the host-side split stays unknown and c12 takes the largest class of the c2 and c3 tables (the iq2_xxs MoE gate/up expert kernel, bound 5.1 pct).

## Round 36 (registered 2026-12-11T18:56:16Z; the round-zero job submitted 2026-12-11T19:02:54Z, ended 2026-12-11T20:40:11Z and is INVALID by V4 - the M1 Ultra
NOT MEASURABLE under the rule as written; the climb stopped 2026-12-11T20:54:50Z, pending the operator's word): the M1 Ultra no-speculation climb, M1U-NS

Operator word (2026-12-11): "The hilclimb should include m1 ultra. Same % goal." - with the hillclimb skill's arguments "m1 ultra and
m3 studio TPS target is 50%". The M1 Ultra (`macstudio-2l0352`) gets a climb of its own on the no-speculation column: depth-0
decode tokens per second of the fixed protocol, +50 % over its round zero. The rule is Part A "Round 36" of `record/FLEET.md`;
the trail is `record/decision-trail-m1ultra-nospec.tsv`.

- Why round zero builds the measurement (measured): the node has no valid depth-0 reading. Six of its last seven jobs are invalid
  by V4 or by proof (rounds 30, 33 and 35, two each); the seventh (round 31, depth 7 only) was valid and clean (paired se 0.132 %).
  The node can measure cleanly - its instability is intermittent - and the cause of the dips is not identified (round 35 at depth 0,
  on clean records: arm spreads of 22.7 %, 26.1 %, 8.5 % and 46.1 %; one run took 190 s where a run takes about 50 s). A plain
  submit of the climb's A/B is expected to fail V4 (inferred).
- The round-zero job is a NULL A/B - one binary (`c1d8ffcd`, `INKLING2_AB_ENV_ONLY=1`, no patch), twelve repetitions
  (`INKLING2_ARM_REPS=12`), ten minutes of sustained decode load before the timed phase (`INKLING2_WARMUP_MIN=10`), and a `state`
  line before and after every run (the load averages, the thermal limits macOS reports, the three processes with the highest CPU
  use - name and per cent). Per repetition `old-d7` | `new-null-d7` | `new-null-d0` | `old-d0`. Nothing is kept or reverted by it:
  every per-pair difference is measurement, never code.
- The harness is the round-30 `run_ab_sync.sh` plus those two changes, written as asserted edits by `tools/m1u_harness.py`; the arms,
  their order, the settle, the bench and the collectors are the round-30 ones. The local gate (`r36-local/gate`) ran it in the job's
  configuration with one repetition: rc=0, thirteen runs with the reference ids. (Its log is not carried here: its `state` lines
  name the processes of the local machine.)
- The rule that adopts or refuses the procedure (written before the job; never relaxed): (a) the job is valid and the depth-0 null
  mean is within +-1.0 % with a standard error <= 2.0 % - this procedure is the baseline command of every round from c1 on;
  (b) anything else - not a measurement procedure for this node: the state lines of the dipped runs are read for the cause, a
  cause a procedure can avoid becomes a new round zero (registered before any submit), and no cause found - or a second round zero
  failing the same way - is reported to the operator as NOT MEASURABLE.
- Rounds c1+ (nothing is submitted before (a)): the baseline is the review branch at `c1d8ffcd` (`bin-old`, rebuilt in every job);
  round zero is its `old-d0` arm of job c1; a round is KEPT / REVERT / NEUTRAL at depth 0 by the registered thresholds (KEPT: paired
  mean >= +1.0 %, se <= max(0.3 %, mean/5), >= 10 of 12 pairs in favour, robust gain >= +1.0 %); the depth-7 gain is reported and
  never decided on. First hypothesis (round c1): the fourteen Metal-side bundle patches kept on the M3 Ultra raise depth-0 tok/s on
  the M1 Ultra by at least +1 %.
- Result (measured; Part B "Round 36 round zero: INVALID by spread - the M1 Ultra is NOT MEASURABLE under the rule as written; the climb
  stops pending the operator's word", written 2026-12-11T20:54:50Z; ledger line 177): the job `job_spv190m41ewarjz`
  (`skippy-inkling2-m1uns-r0-m1ultra-0695fccd2497`) ran 19:03:08Z-20:40:11Z on `macstudio-2l0352` (ab rc=0, no failed arm) and is
  INVALID by V4: every arm's spread is above 12 %. Result file: `record/results/m1uns-r0-m1ultra-0695fccd2497.json`; job log:
  `job-logs/job_spv190m41ewarjz.log`.

  | arm (12 runs) | mean tok/s | spread (max-min)/mean |
  |---|---|---|
  | old-d7 | 41.329 | 13.1 % |
  | new-null-d7 | 42.814 | 13.5 % |
  | new-null-d0 | 22.437 | 13.7 % |
  | old-d0 | 21.815 | 17.6 % |

  Null pairs (new arm over old arm - 1): depth 0 mean +3.015 %, standard error 1.478 %, from -4.414 % to +13.913 %, 9 of 12 above
  zero; depth 7 mean +3.658 %, standard error 1.145 %, from -4.699 % to +8.259 %, 10 of 12. V3: the settle is clean (1502 s) and no
  thermal limit was recorded; the end 1-min load was 1.73 against the limit 1.5. V1 holds: one binary (the log's `new server` line
  names the `old server` path).
- The decision, by the rule as written: the job itself did not fail, so it gets no re-run (the registered re-run is for a failed job).
  Rule (b) then applies: the state lines of the five lowest runs were read. Each of them started on a 1-min load of 1.10 or less and
  the three runs that started at or above 1.5 read high, so the load limit does not predict a slow run. The node is shared -
  WindowServer is in 95 of the 96 top-3 lists, with a virtual machine and the lab's agents - and a burst inside the roughly
  nine-second decode cannot be seen by snapshots taken before and after a run (inferred). No cause a procedure can avoid was found,
  so the M1 Ultra is reported NOT MEASURABLE under the rule as written and the climb stops, pending the operator's word: round zero
  is not fixed, no procedure was adopted, round c1 is not registered, nothing was submitted. The check was not relaxed. The
  operator's options, flagged and not acted on: a quiet node and a new round zero under the same rule; another rule for this node;
  or the M1 Ultra left out of the climb.
- A defect of the reading tool, found on this job and disclosed: the stored result file keeps one false V1 item ("the new server IS
  the old server") and null server fields - its patterns stopped a server path at a space and the lab node's path contains one. The
  tool was fixed after the reading (the patterns take a path with a space; its STATE text now offers a re-run only for a failed job);
  the corrected reading of the same log is in Part B. The result file and its MLflow run (logged once) were not rewritten: the
  metrics do not depend on the server fields.
- Two climbs, one kept set at the end: a patch is kept on a device by that device's own job, so the kept lists of the two climbs may
  differ; whatever is later proposed for PR #404 must carry every kept patch either gated to its device inside the patch, or with a
  measured no-loss at depth 0 on the other device. The commit of a kept win stays flagged to the operator (no branch, no push of
  code without that word).
- Round 35 stays closed and the PR's M1 Ultra row stays empty: its cells are the round-33 bench (main against this change), a
  different job. A reading of this climb is never copied into it.

Tools: `m1u_harness.py` (the harness), `make_m1uns_r0.py` (the bundle and the spec, with their checks), `submit_m1uns.py` (one submit
per round), `m1uns_report.py` (reads the round-zero job log: the rule as written; fixed after the job - server paths with a space, the re-run offered
only for a failed job).

## Round 37 (registered in Part A 2026-12-14T11:28:22Z before the spec and the submit; the job submitted once 2026-12-14T11:29:08Z, ran 2026-12-14T11:46:18Z-2026-12-14T12:44:20Z; measured,
recorded only - written 2026-12-14T12:51:50Z): the M6 b no-speculation climb (M6B-NS) - the round-34 c7 candidate on `macmini-2x4jx1` with the M6 b baseline taken in the same job

Operator words (2026-12-14): 11:21Z "Even if you need to baseline again in m6 do that" - the round's word; 12:26Z "Just target whatever m6 is available" - from here an
M6 spec lists BOTH M6 nodes (`macmini-2x4jx1`, the M6 b, and `macmini-gq7vhw`, the M6 a; `tools/m6_target.py`; `target.nodes` is an any-of list in the lab scheduler
source - INFERRED to be the deployed behaviour). The co-tenant of the M6 a is never touched.

- The job: the c7 spec with exactly four asserted differences (name, node, `node_hw` M6-24GB, priority 50) - `job_zfy3pf72mpxth77`, `skippy-inkling2-m6bns-c7-m6b-5e0f86e6a4a8`,
  bundle `5e0f86e6a4a8`, candidate tree `9c80e81cb443` on `c1d8ffcd`; queued 17 minutes, ran 58.0 minutes; arms `old-d7 | new-kept-d7 | new-kept-d0 | new-c7-d7 |
  `new-c7-d0` | `old-d0` x 6 repetitions (36 timed records); decision `new-c7-d0` vs `new-kept-d0` on the M6 b by the rule as written, RECORDED ONLY.
- MEASURED: depth-0 means old **31.106** | kept **33.51** | c7 31.89 tok/s. Decision `new-c7-d0` vs `new-kept-d0`, paired per repetition: **-4.834 pct** (pairs -5.262, -5.051, -4.871, -4.414, -4.826, -4.578;
  se 0.126, limit 0.967; 0 of 6 pairs in favour; robust -4.835 pct) -> REVERT (a resolving loss at depth 0): the c7 patch is dropped on the M6 b too; nothing committed,
  nothing to PR #404. References: `new-kept-d0` vs `old-d0` +7.728 pct (se 0.203, limit 1.546; 6 of 6; robust 7.729); c7 vs old-d0 +2.52 pct; depth 7 -0.067 pct, reported only.
- The M6 b baseline of this climb is the job's `old-d0` arm, **31.106 tok/s** at depth 0; the standing number is the kept arm (the kept set plus the c6 patch with
  `GGML_METAL_C6_DISPATCH` set), **33.51 tok/s = +7.728 pct** over that baseline. Against the PR #404 row for the kept set without c6 (30.803 tok/s, measured 2026-12-10):
  about +8.8 pct INFERRED, cross-job, not a decision - c6's own paired gain on the M6 b is not measured by this job (it has no c6-off arm). The numeric M6 target
  stays the operator's.
- Validity: V1 nine checks ok; ids `280359ac9279c7e0` in all six arms; settle 1513 s, load 0.66 at the end, records clean; spreads old-d7 0.9, kept-d7 0.8, kept-d0 2.0, c7-d7 0.8, c7-d0 1.4, old-d0 0.9 pct, none excluded. Proof: one
  `C7PROOF` line in each of the six `new-c7-d0` runs and none in any other run; 3217 dispatches per decode step against 3579 in the kept runs (120 groups, 360 nodes elided) -
  the same counts as on the M3 Ultra: the candidate built and fired on the M6 GPU.
- Records: result file `record/results/m6bns-c7-m6b-5e0f86e6a4a8.json` (written once, exported to MLflow once); the trail `record/decision-trail-m6b-nospec.tsv`
  (round zero = the job's `old-d0` arm, then round 37); Part B; the ledger. The same candidate on the M3 Ultra: REVERT, -15.282 pct (the Round 34 c7 bullet above).

## Round 38 (registered in Part A 2026-12-15T00:16:27Z before the spec and the submit; the job submitted once 2026-12-15T00:20:08Z as `job_vkfmws6z68dqa6z`, running from 00:22:22Z to 00:57:37Z on the M6 a `macmini-gq7vhw`: **INVALID**, the same watcher took zero samples - the defect is node-independent; read once with `tools/m6bns_c11.py 11 --write` (plain 32.99 tok/s on the M6 a, control -0.413 pct in band), nothing written; the ONE repeat is the corrected spec m6bns c11b, `job_w1y3c2tw41bp9v5`, submitted once 2026-12-15T01:17:07Z with both M6 nodes - the ADDENDUM to Round 38 in Part A): the M6 b no-speculation climb, M6B-NS - round c11, the host-side call-stack profile


**Round 38 c11b closed INVALID too (read once 2026-12-15T02:05Z) -> NOT MEASURED.** `job_w1y3c2tw41bp9v5` ended SUCCEEDED 2026-12-15T01:54:01Z on the M6 b: the corrected watcher polled 9032 times, fired its trigger once (`WATCH FIRST DECODE SEEN at=1709 poll=7185 prompt=4000 processed=4000`, then `WATCH HPID`) and took zero samples; plain arm 33.44 tok/s over 6 runs (0.194 pct off the standing 33.51), control -1.642 pct out of band; P1 FAIL; nothing written. **The trigger is wrong by design**: `n_prompt_tokens_processed` counts prompt tokens only (`server-context.cpp` lines 4280 and 4404) and is not a decode indicator; after `WATCH HPID` the sampler skipped silently. Reader defect found and fixed at the close-out: `tools/m6bns_c11.py 11b` first resolved to the closed c11 job by name (nothing written; selftest 15 cases now). The M6 climb has no job in flight; its next round follows the M3 Ultra c12 choice (recorded only).
A PROFILE round, no patch, no verdict, nothing kept: where the encode time of a decode step goes on the M6. The c11 spec with exactly
three differences (the job name; `target.nodes` = both M6 nodes from `tools/m6_target.py`, whichever is free first; `node_hw` M6-24GB).
Hypothesis (INFERRED): at least 50 pct of the non-idle samples are in the backend's own per-node code. P3 on the M6 b against the
standing 33.510 tok/s (the kept-d0 arm of round 37); on the M6 a not applied - no number of this climb exists there - and the unsampled
control arm carries the neutrality check. Read with `tools/m6bns_c11.py 11 --write`; the verdict is recorded only. The standing number
of the M6 b stays **33.510 tok/s = +7.728 pct** over its baseline (31.106).

## Round 39 (registered in Part A 2026-12-15T07:20:29Z before the spec and the submit; the job submitted once 2026-12-15T07:22:49Z as `job_y7ckvxwcx5tya60`, ended SUCCEEDED 2026-12-15T08:03:22Z on the M6 b `macmini-2x4jx1`; read once, **MEASURED**: the token is GPU-bound - the matmul class takes 77.5 pct of the step (24.418 ms), 'other' 14.6 pct (916 commands), attention 7.2 pct; E = 1.058 x T; the host part is 0.5 pct, so every host-side class and the command-buffer chunk cap are closed on the M6 b by bound): the **depth-0 profile of the standing configuration on the M6**

A PROFILE round, no patch, no verdict, nothing kept: where the token's time goes on the M6 - GPU-bound as the M3 Ultra measured
(c2: the serialized GPU execute time per compute 1.190 x the token time), or host-bound. The first round after the operator's word of
2026-12-15T06:56Z: the climb runs on the two M6 nodes only (the M3 Ultra climb is stopped at 42.253 tok/s, +15.143 pct over round zero).
Bundle `a09550286976` (the kept set plus c6 with `GGML_METAL_C6_DISPATCH` set; its instrumentation files byte-identical to the M3 c2
bundle), the same cls (`SKIPPY_OPPROFILE=1 GGML_METAL_OP_PROFILE=1`) and pipe (`SKIPPY_PIPELAT=1`) runs at depth 0.
Hypothesis (INFERRED): on the M6 E >= 60 pct of T; falsified below 40 pct. The node's round-20 membench p50 is the floor bandwidth
(160.31 GB/s on the M6 b, 162.19 on the M6 a; one fifth of the M3 Ultra's 811). The spec is the round-38 c11 M6 spec with five asserted
differences (`tools/submit_m6bns_c2.py`); `target.nodes` = both M6 nodes, `node_hw` M6-24GB. Read with `tools/m6bns_profile.py 2 --write`
(selftest 42 checks, written before the job was read); recorded only. The standing number of the M6 b stays **33.510 tok/s = +7.728 pct**
over its baseline (31.106).

## Round 40 (registered in Part A 2026-12-15T09:04:59Z; submitted once 2026-12-15T09:05:21Z as `job_d8ppksf8sac4xnd`, ended SUCCEEDED 2026-12-15T09:40:11Z; MEASURED 2026-12-15T09:50Z, hypothesis MIXED): the **op-level depth-0 profile on the M6** - which ops take the matmul class of round 39

Round 39 read the M6 b step GPU-bound with the matmul class at 77.5 pct of the token time (24.418 ms per compute, MEASURED). Round 40 splits that class by op kind (op, type, shape, fusion group): the standing bundle a09550286976 plus `dspark-nodeprof.patch` last (bundle `1438f6545bed`; the harness of the op-level bundle of the earlier climb, which dumps the `NODEPROF` records into the job log - the a09550286976 harness plus exactly those two lines). A PROFILE round: no performance patch, no verdict; the standing number (33.510 tok/s on the M6 b) does not move. ONE hypothesis: the MoE expert matmuls (`MUL_MAT_ID` over the iq4_nl experts) take at least half of the class; falsified below a third. Both M6 nodes (`tools/m6_target.py`), node_hw `M6-24GB`.

The local gate `r34-local/gate-m6c3/run.sh` ran first (2026-12-15T08:38:08Z to 08:39:38Z, one repetition): all seventeen patches applied with the node-profile patch last and the candidate server built (it compiles on top of the c6 patch), rc=0, `done (failed arms: 0)`, no FATAL, the ids line in every run, the C6PROOF line once in each depth-0 server log, 696 `NODEPROF` op lines with 4 dump headers in the dumped block of both node runs; its verdict script's first run crashed on its own defects, fixed and re-run from the same files: PASS at 08:49:21Z (build and correctness only - the local tokens/s never count).

Reading tool `tools/m6bns_nodeprof.py 3` (kind `m6bns-nodeprofile`), ported and self-tested before the job is read. Validity: V1 the ids line in every run; V2 for both node runs a `NODEPROF` count above zero and a dumped block with a header and at least 200 lines whose counts divide by the header's computes, the C6PROOF line present; V3 the un-instrumented `sweep-d0` mean token time within 5 pct of round 39's 29.779 ms on the M6 b. INVALID writes nothing and is not exported; INVALID once -> the ONE `jy rerun`; twice -> NOT MEASURED. The op table then bounds the candidate round (the MUL_MV_ID thread-shape knobs, the c8 layout switch, the iq2_xxs GEMV variants). An M6 verdict is RECORDED ONLY.

**Result (MEASURED 2026-12-15T09:50Z, `record/results/m6bns-c3-m6b-1438f6545bed.json`, read by `tools/m6bns_nodeprof.py 3`; Part B in `record/FLEET.md`, trail row 6 of `record/decision-trail-m6b-nospec.tsv`).** `job_d8ppksf8sac4xnd` ran 09:05:30Z to 09:40:11Z on the M6 b: `ab rc=0`, no FATAL, V1 and V2 hold, V3 within window (the un-instrumented `sweep-d0` token time 29.211 ms = 34.234 tok/s over six runs, 1.91 pct below round 39's 29.779 ms; drift only, no arm). The instrumented node arm runs at 15.423 tok/s, so every instrumented number is corrected (raw launch time minus the 3.88 us per command buffer calibrated on the no-kernel dispatches; INFERRED correction). The hypothesis is MIXED: the MoE expert matmuls (MUL_MAT_ID) take 38.8 pct of the matmul family's corrected time (34.8 pct raw) - neither at least half nor below a third. The table per compute (T 29.211 ms): the matmul family raw 23.482 ms = 80.4 pct of T, corrected 20.115 ms, in 1073 groups; MUL_MAT_ID corrected 7.802 ms = 26.7 pct of T (iq2_xxs 4.970 ms over 48 launches of 107.43 us, q2_0 1.714 ms over 34 of 54.29 us, iq4_nl 1.118 ms over 14 of 83.75 us); the dense MUL_MAT corrected 12.312 ms over 977 groups (q8_0 GEMVs of ne 3480, 3072 and 2304: 2.516, 2.251 and 2.244 ms over 48 launches each at 50 to 56 us; the single q6_K matmul of 201024 rows 2.532 ms); FLASH_ATTN_EXT 2.004 ms; the small kinds (under 1 MB per launch) corrected 1.645 ms = 5.6 pct of T, the bound of every small op gone (INFERRED). Bounds (INFERRED): the three dense q8_0 GEMV kinds run at 70 to 94 pct of the 160.31 GB/s floor and the q6_K matmul at about 94 pct (K 2304 assumed) - little headroom; the one class with a bound above the bar and no floor argument is the MoE expert GEMV (a 10 pct cut is +2.7 pct tok/s, a 4 pct cut clears the bar): round 41 takes it, its Part A registered before its spec. The standing number stays 33.510 tok/s; an M6 verdict is RECORDED ONLY.

## Round 41 (registered in Part A 2026-12-15T10:05:36Z, amended 10:08:04Z; local gate PASSED 10:23Z; submitted once 2026-12-15T10:32Z as `job_2dga4hdez05nbmw`, ended 2026-12-15T12:30:35.910Z SUCCEEDED on the M6 a; read 2026-12-15T12:32Z: MEASURED, FALSIFIED): the **variant of the MoE expert GEMV** (the iq2_xxs gate_up kernel, 48 launches per token) measured in situ on the M6 - an env-only KNOB round on the standing bundle

Round 40's op table (`record/results/m6bns-c3-m6b-1438f6545bed.json`) puts the MoE expert matmuls at 7.802 ms corrected per token = 26.7 pct of T, the iq2_xxs gate_up kind alone at 4.970 ms over 48 launches (103.5 us each) against a bandwidth floor of 68.2 us (8 experts x 2304 rows x K 2304 in iq2_xxs = 10.94 MB per launch at 160.31 GB/s; INFERRED from the NODEPROF shapes): 66 pct of the floor, a 5.8 pct-of-T headroom. AMENDED in Part A at 2026-12-15T10:08:04Z before any spec: the kept bundle already carries the selector `GGML_METAL_IQ2XXS_MV` (`dspark-iq2kernel-cgoh.patch`, with its per-generation defaults - `off` on the M1, `ru_oh` on the M2, `cg_oh` on the M6 - and the proof line `IQ2XXS_MV_TUNING variant=<v>`); the upstream kernel has `N_SG 2`, `N_R0 4` and K 2304 = 72 chunks walked by 32 threads, the imbalance the owner/helper handoff of `cg_oh` addresses. ONE hypothesis: the kernel is variant-bound on the M6 - a variant of the kept family other than `cg_oh` is faster by the bar. NO new patch: environment-only arms at depth 0 on the standing bundle a09550286976 with `GGML_METAL_C6_DISPATCH=1` in every arm - kept (unset) and A `off`, B `ru_oh`, C `r8`, D `v1`, E `ru`, F `cg_bal`; three sweep rounds, six runs per arm. Decision per arm by the +1.0 pct bar against the kept arm; the best passing arm is KEPT (RECORDED ONLY); none passing -> the variant class of this kernel is closed on the M6 and the next class follows (the `0098` MUL_MV_ID knobs as a bundle round). Validity V1-V4 (V4: the knob as a whole item of the arm's env list and the selected variant in the KNOBPROOF line). Reader ported and self-tested before the job is read; the local gate before the submit.

Local gate `r34-local/gate-m6c4/run.sh` (10:17:39Z to 10:23Z, one repetition on this M5 Max, build and correctness only): rc=0, `done (failed arms: 0)`, ids identical in every run, and the kernel proof per depth-0 arm - `IQ2XXS_MV_TUNING variant=` `cg_oh` (kept), `off` (the reference kernel, selected=0), `ru_oh`, `r8`, `v1`, `ru`, `cg_bal`. Reader `tools/m6bns_iq2var.py` (kind `m6bns-iq2var`; self-test 19 checks): per arm against `new-kept-d0` by the bar, the proof = the knob as a whole item of the run env plus the selected variant in the KNOBPROOF dump, V3 = the kept arm within 5 pct of round 39 on the M6 b. The spec (recovery-src/specs/m6bns-c4-m6b.json) differs from the round-39 c2 spec in the name, the candidate tag, the seven-variant `INKLING2_NEW_ENV`, an empty `INKLING2_DEPTH_SWEEP` (the A/B mode) and an empty `INKLING2_SWEEP_EXTRA`; both M6 nodes; about 96 timed runs, roughly 60 min with the settle.

**Round 41 result (read 2026-12-15T12:32Z, `job_2dga4hdez05nbmw`, the M6 a macmini-gq7vhw, 1 h 47 min).** MEASURED, FALSIFIED: no variant of the iq2_xxs GEMV selector beats the M6 default `cg_oh` by the bar. Depth-0 means over six runs per arm: old 30.510 | kept cg_oh 32.786 | off 32.416 | ru_oh 32.646 | r8 32.174 | v1 27.846 | ru 32.598 | cg_bal 31.026 tok/s; against new-kept-d0: off -1.128 pct (se 0.065), ru_oh -0.424 (se 0.088), r8 -1.864 (se 0.075), v1 -15.067 (se 0.071), ru -0.573 (se 0.102), cg_bal -5.367 (se 0.065) - 0 of 6 pairs in favour for every arm. Validity V1, V2, V4 ok; V3 reported only (this node keeps no reference number of the climb; the kept arm against its own old-d0 arm is +7.458 pct, se 0.103, RECORDED ONLY). The class closes on the M6, nothing is kept, no environment changes; the M6 b standing number stays 33.510 tok/s. Result file `record/results/m6bns-c4-m6b-a09550286976.json` (kind m6bns-iq2var), MLflow run a296f0d939964899954c4368dbc15b4b, trail row 7 of `record/decision-trail-m6b-nospec.tsv`. Next (round 42, c5): the dense q8_0 GEMV of K 64 by its thread shape - bound 2.73 pct of the token (round 40, MEASURED); the iq4_nl MoE knobs are closed by bound (0.27 pct at most, DERIVED).

## Round 42 (registered in Part A 2026-12-15T12:50:34Z, amended 13:19:16Z; local gate PASSED 13:23Z; submitted once 2026-12-15T13:48:38Z as `job_77xm5g1vdx7nj1n` - FAILED at the old-server build on the M6 b 13:49:31Z before any run, an infrastructure failure (sccache: path must be shorter than SUN_LEN), no measurement; the ONE re-run `job_25d0bh7wxtc5vxt` FAILED the same way on the M6 a 13:52:43Z - NOT MEASURED on that path; the re-submission `job_67xnzz2bbv1tg9b` queued 2026-12-15T14:04:08Z with the compiler launcher neutralized in the spec env (CMAKE_C_COMPILER_LAUNCHER=/usr/bin/env, CMAKE_CXX_COMPILER_LAUNCHER=/usr/bin/env, SCCACHE_DISABLE=1; Part A second amendment 14:03Z); re-submitted once as `job_67xnzz2bbv1tg9b`, ended 2026-12-15T15:40:32.060Z SUCCEEDED on the M6 a; read 2026-12-15T15:46Z: MEASURED, KEPT - the sk1 shape +1.940 pct, RECORDED ONLY): the **thread shape of the small-K dense q8_0 GEMV** (node_3561 of Round 40's op table: 4608 result rows, K 64 DERIVED, 96 launches per token, 0.796 ms corrected = 2.73 pct of T at 24 pct of its bandwidth floor, MEASURED Round 40) measured in situ on the M6 - an env-only KNOB round on a new bundle: 41ad949f4e90 = the standing bundle a09550286976 + dspark-mulmv-shape.patch LAST (the patch adds GGML_METAL_MUL_MV_SMALL_K / _NSG / _NR0: for dense q8_0 GEMVs with K at or below the gate the pipeline's simdgroup count and rows-per-simdgroup follow the knobs - r4 and r8 select their own kernel symbols - and the process prints one proof line MUL_MV_TUNING small_k=64 nsg=N nr0=R; default off = the upstream shape nsg=4 nr0=2). Six arms x 6 runs at depth 0 (AB_D0=1, reps 3, ctx 4096): kept (knobs off) | sk1 (NSG=1) | sk1r4 (NSG=1 NR0=4) | sk1r8 (NSG=1 NR0=8) | sk2 (NSG=2) | sk2r4 (NSG=2 NR0=4), GGML_METAL_C6_DISPATCH=1 in every arm, both M6 nodes, priority 50, budget 14400 s, retries 0; 7 cells x 2 depths x 6 = 84 timed runs + 6 warm-ups (about 1 h 55 min DERIVED from Round 40's ~1.2 min per run). Decision as registered: each arm against new-kept-d0 by the rule as written (paired mean >= +1.0 pct, se <= max(0.3 pct, mean/5), >= 5 of 6 pairs in favour, robust gain >= +1.0 pct); KEPT is RECORDED ONLY (the arm's env joins the M6 default env of the next kept state; nothing goes to PR #404 without a word); no arm passing closes the class; validity V1-V4 with the proof (exactly one MUL_MV_TUNING line with the arm's shape per depth-0 arm run, none in kept or old); the M6 a is read against its own old-d0 arm, never against M6 b numbers. Reader tools/m6bns_mulmvshape.py (self-tested; the gate log read in shape mode). Record: Part A in record/FLEET.md, the spec recovery-src/specs/m6bns-c5-m6b.json (derived from the c4 spec: the bundle chunks and digest, the seventeenth patch, the six-arm NEW_ENV, the proof grep), the submit record recovery-src/m6bns-c5-m6b-submit.json, ledger line 313. The first patch draft (bundle bf31eb1f8305) did not compile - the local gate caught it at 13:05:43Z (a hunk that dropped the Q8_0 case label and a wrong local name); the patch was rebuilt and the bundle rebuilt before the spec.

**Round 42 result (read 2026-12-15T15:46Z, `job_67xnzz2bbv1tg9b`, the M6 a macmini-gq7vhw, 1 h 36 min).** MEASURED, KEPT: all five thread-shape arms pass the bar against `new-kept-d0` and the best mean is the kept shape. Depth-0 means over six runs per arm: old 30.765 | kept 33.050 | sk1 33.691 | sk1r4 33.651 | sk1r8 33.626 | sk2 33.425 | sk2r4 33.524 tok/s; against new-kept-d0: sk1 (nsg=1 nr0=2) +1.940 pct (se 0.051, 6 of 6 pairs, robust 1.939), sk1r4 (nsg=1 nr0=4) +1.818 (se 0.082, 6 of 6), sk1r8 (nsg=1 nr0=8) +1.744 (se 0.050, 6 of 6), sk2 (nsg=2 nr0=2) +1.136 (se 0.078, 6 of 6), sk2r4 (nsg=2 nr0=4) +1.435 (se 0.075, 6 of 6); the depth-7 column is reported only (0.050 to -0.202 pct). Validity V1, V2, V4 ok; V3 reported only (this node keeps no reference number of the climb); the proof shape in every depth-0 arm run and in none of the kept or old runs. The kept arm against its own old-d0 arm: +7.426 pct (se 0.090). RECORDED ONLY (no commit, no branch, nothing to PR #404 without a word): the sk1 environment (`GGML_METAL_MUL_MV_SMALL_K=128 GGML_METAL_MUL_MV_NSG=1`, NR0 the default 2) joins the M6 default environment of the next kept state and `dspark-mulmv-shape.patch` joins its kept set; the standing number on the M6 b does not move (33.510 tok/s, round 37). The gain follows the simdgroup count (NSG 1 above NSG 2 above the default 4), less so the rows per threadgroup. The two earlier jobs of the round (`job_77xm5g1vdx7nj1n` on the M6 b, the re-run `job_25d0bh7wxtc5vxt` on the M6 a) FAILED at the build before any run and are never a measurement. Result file `record/results/m6bns-c5-m6b-41ad949f4e90.json`; trail row 8; ledger line 318; Part B entry in `record/FLEET.md`.

## Round 43 (registered in Part A 2026-12-15T16:47:26Z, amended 17:33:06Z; local gate PASSED 17:20:10Z on its second attempt - the first failed the token check of the two workgroup-count arms, which were withdrawn; submitted once 2026-12-15T17:37:15Z as `job_xvyh3zfnjdz51jg`)

**Round 43 result (read 2026-12-15T18:46Z, `job_xvyh3zfnjdz51jg`, the M6 a macmini-gq7vhw, 1 h 07 min).** MEASURED, FALSIFIED: the two FLASH_ATTN_EXT token-split arms do not pass the bar against `new-kept-d0`. Depth-0 means over six runs per arm: old 30.940 | kept 33.877 | s2 33.826 | s4 33.696 tok/s; against new-kept-d0: s2 (nwg=32 nsg=2) -0.151 pct (se 0.227, 3 of 6 pairs in favour), s4 (nwg=32 nsg=4) -0.530 pct (se 0.282, 1 of 6 pairs in favour) - both NEUTRAL: the losses do not resolve at the -1.0 pct the rule asks for. The depth-7 column is reported only (-0.640 and -1.855 pct). V1-V4 ok; the ids are identical in every run; the proof line of the split patch names each arm's split. The class closes: the upstream split (32 workgroups, 1 simdgroup below 2048 KV tokens) is the best of the measured splits; nothing is kept and the M6 b standing number stays 33.510 tok/s (an M6 a result never moves it). Result `record/results/m6bns-c9-m6b-325874c7ea79.json`; reader `tools/m6bns_fasplit.py`; Part B, trail row 9.

## Round 44 (registered in Part A 2026-12-15T19:18:31Z; local gate PASSED 19:36:03Z on its second attempt - the first stopped at once on a wrong patch-count assertion of the gate script, no build, no run; submitted once 2026-12-15T19:50:42Z as `job_pvp4st5xsk7y1h3`)

**Round 44 result (read 2026-12-15T21:17Z, `job_pvp4st5xsk7y1h3`, the M6 a macmini-gq7vhw, 1 h 17 min).** MEASURED, FALSIFIED: the three q2_0 MoE down GEMV thread-shape arms do not pass the bar against `new-kept-d0`. Depth-0 means over six runs per arm: old 30.949 | kept 33.976 | s1 33.973 | s4 33.932 | s1r4 33.847 tok/s; against new-kept-d0: s1 (nsg=1 nr0=8) -0.008 pct (se 0.079, 3 of 6 pairs in favour), s4 (nsg=4 nr0=8) -0.128 pct (se 0.115, 2 of 6), s1r4 (nsg=1 nr0=4) -0.378 pct (se 0.142, 1 of 6) - all NEUTRAL: the losses do not resolve at the -1.0 pct the rule asks for. The depth-7 column is reported only (-0.007, -0.034 and -1.197 pct). V1-V4 ok; the proof line of the shape patch names each arm's shape. The class closes: the default shape (2 simdgroups, 8 rows per thread) is the best of the measured shapes; nothing is kept and the M6 b standing number stays 33.510 tok/s (an M6 a result never moves it). Result `record/results/m6bns-c10-m6b-fadc24a9bafb.json`; reader `tools/m6bns_q2shape.py`; Part B, trail row 10.

## Round 45 (registered in Part A 2026-12-15T21:47:15Z under the number c11; amended 23:03:00Z and 23:16Z; local gate gate-m6c13b PASSED 23:21:11Z Dec 15 after two FAILS - six selector modes abort at model load on the standing bundle; submitted once 2026-12-15T23:22:36Z as `job_0badb8hk5mq02cv`)

**Round 45 result (read 2026-12-16T00:46:56Z, `job_0badb8hk5mq02cv`, the M6 a macmini-gq7vhw, ended 2026-12-16T00:30:51.439Z).** MEASURED, FALSIFIED - no selector-mode arm passes the bar; the environment-only iq2_xxs kernel-mode class closes on the M6; the six uninstantiated modes stay a patch-level question. Depth-0 means over six runs per arm: old 30.895 | kept 33.879 | cg 33.858 | f4c 32.435 tok/s; against `new-kept-d0`: cg (the default arithmetic without the owner/helper handoff (nobal)) -0.063 pct (se 0.130, limit 0.300, 3 of 6 pairs in favour, robust -0.063 pct); f4c (the float4 codebook in constant memory with the handoff (f4c_oh)) -4.261 pct (se 0.113, limit 0.852, 0 of 6 pairs in favour, robust -4.261 pct). V1 ok, V2 ok (the reference ids in every run), V3 reported only, V4 ok (spreads 0.200 to 1.000 pct). Result `record/results/m6bns-c13-m6b-41ad949f4e90.json`; trail row 11.

**Decision.** No arm passes the bar: FALSIFIED. The hypothesis - on the M6 the default cg_oh is not the fastest bit-identical arithmetic of the family - is falsified for the two modes the standing bundle instantiates for this shape beside the default (round 41 had measured off, ru_oh, r8, v1, ru and cg_bal; this round measured cg, the default arithmetic without the handoff, and f4c_oh). The environment-only iq2_xxs kernel-mode class closes for good on the M6: every selector value this bundle can run at this shape has now been measured. The six modes the bundle does not instantiate (f16t_oh, f16c_oh, mk_oh, mkc_oh, f4t_oh, g64_oh) stay a PATCH-level question - a bundle that instantiates them for this shape - as the second amendment says. Nothing kept, RECORDED ONLY (no commit, no branch, nothing to PR #404 without a word). Reading the two arms: the owner/helper handoff is worth nothing measurable at this shape on the M6 a (cg without the handoff is within noise of the default: -0.063 pct, se 0.130, 3 of 6 pairs in favour), and the float4 codebook in constant memory is a measured loss (-4.261 pct, se 0.113, 0 of 6 pairs in favour). The default selector value stays cg_oh.

**Next.** By the registered order: the six withdrawn selector modes as a patch-level question (a bundle that instantiates them for this shape; the kernel is 17.0 pct of the token, MEASURED round 40), then the small kinds as a fusion patch class (5.6 pct of T) - each registered in Part A before its spec.

## Round 46 (registered in Part A 2026-12-16T02:24:45Z; local gate `r34-local/gate-m6c14` PASSED 02:44:33Z Dec 16 on its first run, seven cells, no arm withdrawn; submitted once 2026-12-16T02:48:31Z as `job_y371cx94gpkz5gt` on the bundle `043788d69b66`)

**Round 46 result (read 2026-12-16T04:48:18Z, `job_y371cx94gpkz5gt`, the M6 b macmini-2x4jx1, ended 2026-12-16T04:37:08.814Z).** MEASURED, FALSIFIED - none of the six owner/helper arms passes the bar; the iq2_xxs chunk-sum kernel family closes on the M6 for good. Depth-0 means over six runs per arm: old 30.683 | kept 33.475 | f16t 21.480 | f16c 22.132 | mk 25.683 | mkc 29.147 | f4t 31.994 | g64 33.099 tok/s; against `new-kept-d0`: f16t_oh (the 16 KB float table in threadgroup memory, the sign folded in) -35.833 pct (se 0.082, limit 7.167, 0 of 6 pairs in favour, robust -35.833 pct); f16c_oh (the same table in constant memory) -33.885 pct (se 0.081, limit 6.777, 0 of 6 pairs in favour, robust -33.886 pct); mk_oh (the float codebook plus the sign-mask table in threadgroup memory, sign by xor) -23.276 pct (se 0.065, limit 4.655, 0 of 6 pairs in favour, robust -23.276 pct); mkc_oh (the same two tables in constant memory) -12.928 pct (se 0.096, limit 2.586, 0 of 6 pairs in favour, robust -12.928 pct); f4t_oh (the float codebook as two float4 per lattice vector) -4.423 pct (se 0.061, limit 0.885, 0 of 6 pairs in favour, robust -4.424 pct); g64_oh (the lattice sums by groups of 64) -1.121 pct (se 0.107, limit 0.300, 0 of 6 pairs in favour, robust -1.121 pct). V1 ok, V2 ok (the reference ids in every run), V3 ok on the M6 b (the kept mean 33.475 tok/s against the round-39 reference 33.580: -0.313 pct, window 5 pct), V4 ok (the spreads 0.200 to 0.900 pct, no dipped run). Result `record/results/m6bns-c14-m6b-043788d69b66.json`; trail row 12.

**Decision.** No arm passes the bar: FALSIFIED. The hypothesis - on the M6 at least one of the six owner/helper forms (f16t_oh, f16c_oh, mk_oh, mkc_oh, f4t_oh, g64_oh) is faster than the default cg_oh by the bar at depth 0 - is falsified. With rounds 41 and 45 (as Part A records them, MEASURED on the M6 a: off -1.128, ru_oh -0.424, r8 -1.864, v1 -15.067, ru -0.573, cg_bal -5.367, cg -0.063, f4c_oh -4.261 pct) every mode of the iq2_xxs chunk-sum kernel family has now been measured at this shape: the family closes on the M6 for good. The patch is not kept; nothing kept, RECORDED ONLY (no commit, no branch, nothing to PR #404 without a word). Reading the arms against the kept arm: f16t_oh (the 16 KB float table in threadgroup memory, the sign folded in) -35.833 pct (se 0.082, limit 7.167, 0 of 6 pairs in favour, robust -35.833 pct); f16c_oh (the same table in constant memory) -33.885 pct (se 0.081, limit 6.777, 0 of 6 pairs in favour, robust -33.886 pct); mk_oh (the float codebook plus the sign-mask table in threadgroup memory, sign by xor) -23.276 pct (se 0.065, limit 4.655, 0 of 6 pairs in favour, robust -23.276 pct); mkc_oh (the same two tables in constant memory) -12.928 pct (se 0.096, limit 2.586, 0 of 6 pairs in favour, robust -12.928 pct); f4t_oh (the float codebook as two float4 per lattice vector) -4.423 pct (se 0.061, limit 0.885, 0 of 6 pairs in favour, robust -4.424 pct); g64_oh (the lattice sums by groups of 64) -1.121 pct (se 0.107, limit 0.300, 0 of 6 pairs in favour, robust -1.121 pct). The default selector value stays cg_oh.

**Next.** By the registered order: the FLASH_ATTN_EXT vec kernel f32 path (up to 3.9 pct of T, a kernel rewrite; its mechanism is read and the round registered in Part A before its spec), then the small kinds (about 3.6 pct of T, DERIVED over 87 kinds) - each registered in Part A before its spec.

## Round 47 (registered in Part A 2026-12-16T07:20:40Z, amended 08:06:05Z and 08:51:37Z; local gate `r34-local/gate-m6c15b` PASSED 08:23:24Z Dec 16, five cells, no arm withdrawn; submitted once 2026-12-16T09:07:41Z as `job_cbdct01xa52b6j6` on the bundle `b4545b536a96`)

**Round 47 result (read 2026-12-16T10:37:27Z, `job_cbdct01xa52b6j6`, the M6 b macmini-2x4jx1, ended 2026-12-16T10:24:14.119Z).** MEASURED, FALSIFIED - none of the three per-thread split arms passes the bar against the kept arm at the decode shape. Depth-0 means over six runs per arm: old 31.085 | kept 34.141 | d12 34.204 | d14 34.300 | d24 34.021 tok/s; against `new-kept-d0`: (Q 1, NE 2) (the per-thread split Q 1, NE 2 through GGML_METAL_FA_VEC_CFG=1,2) 0.185 pct (se 0.190, limit 0.300, 4 of 6 pairs in favour, robust 0.184 pct); (Q 1, NE 4) (the per-thread split Q 1, NE 4 through GGML_METAL_FA_VEC_CFG=1,4) 0.467 pct (se 0.220, limit 0.300, 5 of 6 pairs in favour, robust 0.465 pct); (Q 2, NE 4) (the per-thread split Q 2, NE 4 through GGML_METAL_FA_VEC_CFG=2,4) -0.352 pct (se 0.221, limit 0.300, 1 of 6 pairs in favour, robust -0.354 pct). The kept pick of the job at the decode key `q=1 ne=1 src=baseline`; no arm repeats the kept pick of this job at the decode key. V1 ok, V2 ok (the reference ids in every run), V3 ok on the M6 b (the kept mean 34.141 tok/s against the round-39 reference 33.580: 1.671 pct, window 5 pct), V4 ok (the spreads 0.100 to 1.400 pct, no dipped run). Result `record/results/m6bns-c15-m6b-b4545b536a96.json`; trail row 13.

**Decision.** No arm passes the bar: FALSIFIED. The hypothesis - on the M6 at the decode shape (q4_0 K/V, head 128, KV bucket 2, one query) a per-thread work split other than the kept pick, one of (Q 1, NE 2), (Q 1, NE 4), (Q 2, NE 4), is faster than that pick by the bar at depth 0 - is falsified on this node: the per-thread work split of the vec q4_0 kernel at the decode shape closes on the M6 for the splits tried here. The kept pick of this job at the decode key: `q=1 ne=1 src=baseline`; no arm repeats the kept pick of this job at the decode key. Reading the arms against the kept arm: (Q 1, NE 2) (the per-thread split Q 1, NE 2 through GGML_METAL_FA_VEC_CFG=1,2) 0.185 pct (se 0.190, limit 0.300, 4 of 6 pairs in favour, robust 0.184 pct); (Q 1, NE 4) (the per-thread split Q 1, NE 4 through GGML_METAL_FA_VEC_CFG=1,4) 0.467 pct (se 0.220, limit 0.300, 5 of 6 pairs in favour, robust 0.465 pct); (Q 2, NE 4) (the per-thread split Q 2, NE 4 through GGML_METAL_FA_VEC_CFG=2,4) -0.352 pct (se 0.221, limit 0.300, 1 of 6 pairs in favour, robust -0.354 pct). Nothing kept, RECORDED ONLY (no commit, no branch, nothing to PR #404 without a word).

**Next.** By the registered order: no arm reached +0.5 pct with a standard error within the limit of the rule, so the other instantiated splits (2,1), (2,2), (4,1), (4,2), (4,4) are NOT tried; the next class, the small kinds (about 3.6 pct of T, DERIVED), follows - registered in Part A before its spec.

## Round 48 (registered in Part A 2026-12-16T13:07:07Z, amended 14:36:29Z; local gates `r34-local/gate-m6c16` PASSED 13:04:29Z and `r34-local/gate-m6c16r2` PASSED 14:35:19Z Dec 16; bundle `58f0be0e2673` = the standing bundle with only the harness record block added)

**Round 48 result (read 2026-12-16T15:19:56Z; two jobs; NOT MEASURED, the round closed by the registered rule).** The unfused-dispatch STRUCTURE PROFILE of the standing state at depth 0 (a PROFILE round: no patch of the kernels, no verdict; the standing number stays 33.510 tok/s). The first job `job_cq8ejt68qhkq13k` (the M6 a, 13:18:06Z to 14:06:01Z Dec 16) ran NO instrumented arm: the spec set INKLING2_DEPTH_SWEEP empty and the harness schedules the INKLING2_SWEEP_EXTRA arms inside the depth-sweep block - INVALID by V1; the registered `jy rerun` was not spent (deterministic; the agent's decision, told to the operator). The revised spec r2 (the single difference INKLING2_DEPTH_SWEEP 0; the new gate proves the scheduling behaviourally with a stub `run_bench`) ran as `job_k7v24rkwh3x7hnq` (the M6 b, 14:37:34Z to 15:11:50Z Dec 16): the instrumented arm RAN (RECORDS ... OPUNFUSED count=206 per run, 160 dump lines in the job log) but printed no OPUNFUSEDCTX line - the patch prints it only when pipe_t0 is non-zero, after the pipe flush of the synchronize (INFERRED cause) - so the registered reader reads INVALID by V1; by the amendment (the first INVALID counts as the first) NOT MEASURED. No result file, no MLflow run. Kept facts (MEASURED, this job's KNOBPROOF): step_nodes 11473, step_dispatches 3577, step_elided 2762. An EXPLORATORY read of the dump lines (pairs by dump order; `recovery-src/explore_c16.py`, output `explore-c16-1522Z.txt`; never the measurement): the modal per-step table occurs 148 of 158 pairs - 75 kinds, 2563 single ops per step; the 41 kinds repeated at least 16 times per step carry 2394 singles = 93.4 pct (CONT (1,2304) 199, CONCAT (2304,2) 135, RMS_NORM (2304) 102, MUL_MAT_ID (2304x8) 96, MUL_MAT (1024), (4608), (64) 96 each, the dense GEMVs 48 each, FLASH_ATTN_EXT 48, the router-path MUL_MAT and SOFT_MAX 11 to 33 each); the round-40 time join (instrumented, overstated) ranks MUL_MAT_ID first, then the dense GEMVs, FLASH_ATTN_EXT, MUL_MAT (1024). Next: round 49, a fusion round of the glue chain chosen from that structure, registered in Part A before its spec.

## Round 49 (registered in Part A 2026-12-16T19:12:51Z; local gate `r49-local/gate-m6c17` PASSED 19:06:06Z Dec 16; submitted once 19:13:46Z Dec 16 as `job_6v0bk8tyvp9kd8b` - INVALID, the lab presumed it dead; the ONE `jy rerun` 20:18:05Z Dec 16 as `job_tfbks8yjr148kzk`, ended SUCCEEDED 21:44:44Z; MEASURED 21:49Z: FALSIFIED; bundle `a95fe8830249` = `58f0be0e2673` + `dspark-rpt-gain.patch` LAST)

**Round 49 result (read 2026-12-16T21:49:01Z; `job_tfbks8yjr148kzk`, the M6 b macmini-2x4jx1; MEASURED, FALSIFIED - the round closed by the registered rule).** The tiny-K dense q8_0 GEMV (the loop-block control-gain projection, 64 x 4608, 96 per decode step) by a one-row-per-thread kernel (`kernel_mul_mv_q8_0_f32_rpt`, behind `GGML_METAL_MUL_MV_Q8_RPT=64` and `GGML_METAL_MUL_MV_Q8_RPT_TG=<32|64|128|256>`, default off) swept by its threadgroup size against the kept arm at depth 0: the means over six runs (tok/s) old 30.903 | kept 33.982 | rpt32 34.067 | rpt64 34.043 | rpt128 34.053 | rpt256 34.029; the paired gains against kept +0.250, +0.179, +0.210 and +0.141 pct (se 0.055, 0.047, 0.069 and 0.097; 6, 6, 5 and 4 of 6 pairs in favour; the robust gains equal the means) - all four arms NEUTRAL, none at the bar of +1.0 pct; depth 7 reported only (-0.007, -0.106, -0.200 and -0.232 pct); V1-V4 ok; the kept arm against old-d0 +9.962 pct (se 0.083). NOTHING KEPT: the standing number stays 33.510 tok/s (MEASURED, round 37) against the baseline 31.106; the target stays 49.770 tok/s (DERIVED, +60 pct). The bound of 3.3 to 4.1 pct of the token (DERIVED from the round-40 instrumented table: 12.17 us per op) was optimistic: INFERRED lesson - the instrumented per-op table carries a fixed per-op cost, so its small-op rows are upper bounds (a 4.0 pct row gained +0.250 pct). The first job ended FAILED 20:06:09Z Dec 16 with status_detail "no heartbeat for 300s; presumed dead"; its log stops at 20:01:20Z on the last bench run of its second A/B pass; no timed record: INVALID, and the registered ONE re-run measured (never a third job). Result file `record/results/m6bns-c17-m6b-a95fe8830249-rerun.json` (the reader names the file of a re-run with the suffix -rerun); MLflow run `590e9108d61c4c169acfabe4d74f9d8b` (52 metrics and the artifacts; the exporter got its branch for the kind `m6bns-rpt` at 22:00Z Dec 16). Part B: the `record/FLEET.md` entries of 19:24:03Z, 20:18:56Z and 21:51:08Z; the trail row c17 (round 49); ledger lines 376, 378 and 382.

## Round 50 (registered in Part A 2026-12-16T22:54:52Z; local gate `r50-local/gate-m6c18` PASSED 22:48:48Z Dec 16; submitted once 22:56:28Z Dec 16 as `job_qq24xrkybyf2v0n`, ended SUCCEEDED 00:20:41Z Dec 17; MEASURED 00:31Z Dec 17: FALSIFIED; bundle `b93c5aca1ea2` = `58f0be0e2673` + `dspark-nop-dispatch.patch` LAST)

**Round 50 result (read 2026-12-17T00:31Z; `job_qq24xrkybyf2v0n`, the M6 b macmini-2x4jx1; MEASURED, FALSIFIED by the registered rule - a PROFILE round, nothing kept).** The dispatch-cost measurement: n EMPTY dispatches (one threadgroup of 32 threads on a private 64-byte buffer, `kernel_skippy_nop`) added to the first command buffer of every graph compute, n = 0 / 250 / 500 / 1000 by `GGML_METAL_NOP_DISPATCHES`, against the kept arm at depth 0. Depth-0 means over six runs: old 30.693 | kept 33.598 | nop250 33.546 | nop500 33.526 | nop1000 33.516 tok/s. The paired cost in ms per token: nop250 0.046 (se 0.059), nop500 0.064 (se 0.090), nop1000 0.072 (se 0.070) - dT1000 + 2 se = 0.212 ms, below the 1.0 ms falsity line (CONFIRMED needed 3.0 ms). The slope over n: 0.066 us per dispatch (se 0.064). By the registered consequence the small-kinds class (CONT / CONCAT / RMS_NORM glue chains) closes by measurement: all 3577 dispatches of the step are bounded at 0.24 ms of 29.78 ms = 0.8 pct of T at the point estimate (1.6 pct at the slope plus one se), below the +1.0 pct bar. The kernel classes follow by bound: the MoE gate_up iq2_xxs kernel (66 pct of its bytes floor, about 5.8 pct), then FLASH_ATTN_EXT (43 pct of floor, about 3 to 4 pct). Standing 33.510 tok/s (round 37) unchanged. Result `record/results/m6bns-c18-m6b-b93c5aca1ea2.json`; MLflow run 0b09aceb9f494ffcb719dc4484dfaf99; trail row c18 (round 50).

## Round 51 (registered in Part A 2026-12-17T01:21:53Z, amended with the bundle id 02:25:25Z; local gate `r51-local/gate-m6c19` PASSED 01:50:46Z Dec 17; submitted once 02:28:24Z Dec 17 as `job_716yendsyzxch57`, ended SUCCEEDED 03:36:40Z Dec 17 on the M6 a macmini-gq7vhw; MEASURED 03:48Z Dec 17: FALSIFIED, nothing kept, the standing tree reverted; bundle `2294f890b023` = `58f0be0e2673` + `dspark-iq2xxs-prefetch.patch` LAST)

**Round 51 in flight (written 2026-12-17T02:38Z; `job_716yendsyzxch57`, both M6 nodes any-of).** The MoE gate_up iq2_xxs GEMV kernel (`kernel_mul_mv_id_iq2_xxs_f32_v2cg_oh`, 17.0 pct of T at 66 pct of its bytes floor, MEASURED round 40) with a software-pipelined chunk loop: the lane's y loads of the next chunks issued before the compute of the current chunk, as a separate template `kernel_mul_mv_iq2_xxs_f32_v2pf_impl<PF, args_t>` (PF 2 a 2-deep ring, PF 4 every chunk first; the cg_oh owner/helper mapping and the arithmetic unchanged; the 8 weight bytes per row per chunk stay read in the compute) behind the selector `GGML_METAL_IQ2XXS_MV=<pf2|pf4>` (one proof line per process `IQ2XXS_MV_TUNING variant=<v> smem=<n> selected=1`). Arms on the one candidate binary: old; kept (the standing env, the selector unset = cg_oh); pf2; pf4. Registered rule: per pf arm the paired gain of new-<arm>-d0 against new-kept-d0 over six interleaved repetitions; the candidate = the pf arm with the larger paired mean; KEPT if paired mean >= +1.0 pct, se <= max(0.3 pct, mean / 5), at least 5 of 6 pairs in favour and robust gain >= +1.0 pct; else REVERT (nothing kept); RECORDED ONLY on an M6 node. Bounds (DERIVED): the bytes floor of the kernel is 5.8 pct of T; the bar needs the kernel 5.9 pct faster. Consequences: KEPT - the mode joins the kept env of the next spec and the class stays open for a y-vector preload structure; FALSIFIED - the load-scheduling class closes at 2- and 4-deep prefetch and the FLASH_ATTN_EXT f32 inner path (up to 3.9 pct) follows by bound. Reader `tools/m6bns_iq2pf.py` (kind `m6bns-iq2pf`; selftest 20 checks); the local gate PASSED 18 checks (the real-path common-prefix check and the static identity of the arithmetic stand in for the per-launch comparison on random blocks - recorded in the Part A amendment). The standing number does not move until the reading: 33.510 tok/s (MEASURED, round 37) against the baseline 31.106 and the target 49.770 (DERIVED).
**Round 51 result (read 2026-12-17T03:48Z; `job_716yendsyzxch57`, the M6 a macmini-gq7vhw; MEASURED, FALSIFIED by the registered rule - nothing kept).** The software-pipelined chunk loop of the MoE gate_up iq2_xxs GEMV (`GGML_METAL_IQ2XXS_MV=pf2` / `pf4`: the lane's y loads of the next 2 or 4 chunks issued before the compute of the current chunk, the mapping and arithmetic unchanged) against the kept arm at depth 0 on the one candidate binary. Depth-0 means over six runs: old 30.916 | kept 33.964 | pf2 29.551 | pf4 30.590 tok/s. Paired gain against kept-d0: pf2 -12.993 pct (se 0.054; 0 of 6 pairs in favour; pairs -13.205, -12.958, -13.037, -12.946, -13.013, -12.797), pf4 -9.934 pct (se 0.028; 0 of 6; pairs -10.011, -9.960, -9.887, -9.916, -10.000, -9.833). Against old-d0: pf2 -4.415 pct, pf4 -1.055 pct; kept against old-d0 9.859 pct (se 0.072). Depth 7 (reported only): pf2 -22.221 pct, pf4 -15.192 pct. Checks: V1 ok, V2 ok, V3 reported only (the M6 a kept against the round-50 M6 b kept 1.089 pct - two nodes, not a comparison), V4 ok (spreads at most 0.900 pct); settle and load records clean. KEPT needed the larger paired mean at or above +1.0 pct with at least 5 of 6 pairs in favour: the candidate (pf4) reads -9.934 pct with 0 of 6. **FALSIFIED. REVERT - nothing kept.** The standing number stays 33.510 tok/s (MEASURED, round 37) against the baseline 31.106; the target stays 49.770 (DERIVED, +60 pct). INFERRED from the two arms: the loop is not latency-bound on its y loads (the hardware already overlaps them) and the extra live state per lane (64 floats for pf2, 128 for pf4) costs registers - the kernel sits at a register-pressure knee (a step loss of 10 to 13 pct from 256 to 512 B of live state per lane). The registered consequence: the load-scheduling class of this kernel closes at 2- and 4-deep prefetch BY MEASUREMENT; the FLASH_ATTN_EXT f32 inner path (up to 3.9 pct of T, DERIVED from round 40; round 43 swept only its token split) is the next class by bound. The two standing-tree files were reverted to their pristine sha256 at 2026-12-17T03:49:30Z and verified; result `record/results/m6bns-c19-m6b-2294f890b023.json` (written once); MLflow run 329f56487c4b452a8db557a30f3966f3 (exported once); trail row c19 (round 51) in `record/decision-trail-m6b-nospec.tsv`.


## Round 52 (registered in Part A 2026-12-17T04:22:10Z, amended with the bundle id 04:59:52Z; local gate `r52-local/gate-m6c20` PASSED 04:51:52Z Dec 17; submitted once 05:00:30Z Dec 17 as `job_807kj324hk4n5yg`, ended SUCCEEDED 06:07:41Z Dec 17 on the M6 a macmini-gq7vhw; MEASURED 07:27Z Dec 17: FALSIFIED, nothing kept (the standing tree was already pristine); bundle `9560744f4f04` = `58f0be0e2673` + `dspark-favec-inner.patch` LAST)

**Round 52 in flight (written 2026-12-17T05:06:46Z; `job_807kj324hk4n5yg`, both M6 nodes any-of).** The FLASH_ATTN_EXT vec kernel (`kernel_flash_attn_ext_vec`, the q4_0 K/V instantiation at head 128 with the baseline split Q 1 / NE 1 that every decode step picks - `FA_VEC_PICK ... type=q4_0 ... q=1 ne=1 src=baseline`, MEASURED in the round-51 job log; up to 3.9 pct of T, DERIVED from round 40) with its INNER PRODUCTS IN HALF instead of f32: the function constant `FC_FLASH_ATTN_EXT_VEC + 24` read by two expression-level macros `FA_INNER_DOT` / `FA_INNER_MUL` at 4 + 4 sites of `kernels/fa_vec_common.metal` (the accumulators, the reductions and the softmax stay float in every mode; `is_same` guards keep the f32-KV instantiation compiling) behind the process-wide selector `GGML_METAL_FA_VEC_INNER=<qk|hv>` (unset = f32, the standing arithmetic; one proof line per process `FA_VEC_INNER variant=<f32|qk|hv> selected=1`; the pipeline name carries `_inner=<n>`). Arms on the one candidate binary: old; kept (the standing env, the selector unset = f32); qk (the QK dot in half); hv (the QK dot and the V product in half). Registered rule: per arm the paired gain of new-<arm>-d0 against new-kept-d0 over six interleaved repetitions; the candidate = the arm with the larger paired mean; KEPT if paired mean >= +1.0 pct, se <= max(0.3 pct, mean / 5), at least 5 of 6 pairs in favour and robust gain >= +1.0 pct; else REVERT (nothing kept); RECORDED ONLY on an M6 node. Numerics criterion registered BEFORE the measurement: each candidate generation shares at least its first 16 greedy tokens with every kept generation (instead of the 32-token common prefix of the identical-arithmetic rounds); the local gate met it with the FULL 32-token kept prefix (L_KEPT 32; shortest agreements 32 / 32 / 32 / 32 for qk, hv, qk2, hv2 - a LOCAL observation, never a measurement). Bounds (DERIVED): the bar needs the kernel at least 26 pct faster; a KEPT verdict adds at most about 1 pct to the standing number. Consequences: KEPT - the selector joins the kept env of the next spec (RECORDED ONLY) and the class stays open; FALSIFIED - the arithmetic-precision structure closes and the FLASH_ATTN_EXT class closes on the M6 (the split of round 47 and the NWG / NSG split of round 43 already swept); the next round is the next unswept structure in the Metal backend by bound. Built in the 04:15Z and 04:30Z passes of Dec 17 (the 04:30Z pass of fleet-watch-88 carried it from the gate verdict to the submit): the first local build failed on the f32-KV instantiation of the V macro (repaired to explicit conversions before any use; patch sha256 `c6a625f98d65288bd6680b7e8596a708f5aa6bc7852af0f10f0c3bbd9a93afd7`, +37 -10 over 2 files); the local gate needed three tool repairs before its verdict (the dequantize counts, the proof regex groups, the numerical check's format operator), none touching the candidate or the criterion. Reader `tools/m6bns_fainner.py 20` (kind `m6bns-fainner`; selftest 20 checks, 0 failed; its V3 reference is the round-50 kept number on the M6 b, MEASURED, because round 51 ran on the M6 a); the exporter branch added before any read; spec sha256 `584839312d3ca21f` (port 19630, priority 50, budget 14400 s, retries 0, both M6 nodes, node_hw M6-24GB). The standing tree was reverted to pristine after the bundle (sha-verified); the bundle carries the candidate. Honest plateau: standing 33.510 tok/s MEASURED (round 37) against the baseline 31.106 and the target 49.770 DERIVED.
**Round 52 result (read 2026-12-17T07:27Z; `job_807kj324hk4n5yg`, the M6 a macmini-gq7vhw; MEASURED, FALSIFIED by the registered rule - nothing kept).** The FLASH_ATTN_EXT vec kernel (q4_0 K/V, head 128, the baseline split Q 1 / NE 1) with its inner products in half (`GGML_METAL_FA_VEC_INNER=qk`: the QK dot; `hv`: both products; the accumulators, the reductions and the softmax in float) against the kept arm at depth 0 on the one candidate binary. Depth-0 means over six runs: old 31.011 | kept 34.104 | qk 34.030 | hv 32.896 tok/s. Paired gain against kept-d0: qk -0.218 pct (se 0.084; 1 of 6 pairs in favour; pairs -0.489, 0.039, -0.240, -0.408, -0.041, -0.171), hv -3.542 pct (se 0.099; 0 of 6; pairs -3.918, -3.347, -3.540, -3.720, -3.265, -3.465). Against old-d0: qk 9.736 pct, hv 6.081 pct; kept against old-d0 9.977 pct (se 0.106). Depth 7 (reported only): qk -0.970 pct, hv -3.583 pct. Checks: V1 ok, V2 ok, V3 reported only (the M6 a kept against the round-50 M6 b kept 1.506 pct - two nodes, not a comparison), V4 ok (spreads at most 0.800 pct); settle and load records clean. KEPT needed the larger paired mean at or above +1.0 pct with at least 5 of 6 pairs in favour: the candidate (qk) reads -0.218 pct with 1 of 6. **FALSIFIED. REVERT - nothing kept.** The standing number stays 33.510 tok/s (MEASURED, round 37) against the baseline 31.106; the target stays 49.770 (DERIVED, +60 pct). INFERRED from the two arms: the kernel waits on its K/V loads and its softmax and reduction work, not on the f32 multiply-accumulate of the dots; hv (both products) loses about sixteen times more than qk because the V product feeds the float accumulation (conversions and lost mantissa on the output side). The registered consequence: the inner-product arithmetic structure is not a lever on this kernel, and with its token/thread split (round 43) and its Q/NE mapping (round 47) also measured as losses, the FLASH_ATTN_EXT class closes on the M6; what remains by bound is the MoE gate_up iq2_xxs kernel (5.8 pct of T, DERIVED; its load scheduling, arithmetic modes and thread shape closed) and the q2_0 down kernel (1.5 pct). The standing tree was reverted to pristine at 2026-12-17T05:04:03Z Dec 17, right after the bundle was built; result `record/results/m6bns-c20-m6b-9560744f4f04.json` (written once); MLflow run 1fa988b85a0f4d4994c80a5c7caba6e0 (exported once); trail row c20 (round 52) in `record/decision-trail-m6b-nospec.tsv`.


## Round 29: the flash-attention vec row at the fleet point (decided on all three devices)

Step 1 swept that setting on the attention kernel alone, per GPU generation, under a
gate written before any result (`record/results/fleet-r29-tune-*.json`). The M6 b
(family 11) and both M5 Pros (family 10) pass: the setting their table uses today is
not the fastest. The M3 Ultra (family 9), the M2 Air (family 8) and the M1 Ultra
(family 7) are closed, so nothing is built for them: on the first two the table's
setting already is the fastest; on the M1 Ultra the (2, 4) setting is 37.5 % faster in
the KV 8192 cell but only 4.2 % in the fleet-point cell (KV 3072), and the gate asks
for 15 % in each cell. All six sweeps are read (`fleet-r29-tune-*.json`).

Step 2 (registered 2026-12-10T12:29:41Z, Part A) measures the row in the full model,
on the old base plus the kept stack: `old`, `defaults` (the new row), `table` (the row
before the round, selected through a measurement switch) and `alt`, six pairs per job,
one job each on the M5 Pro A, the M5 Pro B and the M6 b, submitted once at 12:49Z
(`bundles/b4c2f1b83a40/`). The verdicts are taken by `tools/r29_verdict.py` and recorded
by `tools/r29_closeout.py`, which was written and self-tested before any of the three
jobs ended (Part B, 13:18:42Z): a kept row changes a standing number,
`record/verdicts.json`, the lab table and - on the M6 b - the decision trail through
that one write path.

Step 2 - all three jobs valid, the verdicts by the rule as written (2026-12-10T13:33:58Z for
the M5 Pros, 13:49:43Z for the M6 b; `record/FLEET.md`, Part B). `table` is the row before
the round: (1, 4) on the M5 Pros, (1, 1) on the M6 b.

| Device | table row, tok/s | new row (2, 4), tok/s | new row against table (paired mean, se, pairs) | Decision by the rule as written |
|---|---:|---:|---|---|
| M5 Pro A | 105.513 | 106.451 | +0.888 % (se 0.110 %, 6 of 6) | REJECTED - below the +1.0 % bar; the lever is closed for this generation |
| M5 Pro B | 103.894 | 104.745 | +0.821 % (se 0.158 %, 6 of 6) | REJECTED - below the +1.0 % bar; the lever is closed for this generation |
| M6 b | 72.376 | 73.909 | +2.118 % (se 0.118 %, 6 of 6) | KEPT - the row for GPU family 11 becomes a patch of the kept stack; the M6 b standing number is 73.909 |

For a reviewer: the gain is consistent (six of six pairs on each node, the mean several
times its standard error) but under the +1.0 % the rule asks for, so nothing is built
for the M5 Pros and their standing numbers stay. The setting was 26-29 % faster on the
attention kernel alone (step 1); the round 18 command profile puts attention at about a
tenth of a step on the M5 Pro, so the whole-model gain is under 1 %.

On the M6 b the same step-1 gain (+81 % on the attention kernel) is +2.1 % in the full
model, above the bar: the row is kept and the M6 b standing number moves from 72.278 to
73.909 tok/s (60.1 % of its measured ceiling; +35.3 % still to the 100 tok/s target).
Because the two families of the one candidate file got different verdicts, the kept file
carries only the row that was kept: `dspark-favec-m6-row.patch` (sha256 `611cfc49…` in
`kept-file/`, built by `tools/make_r29_kept_patch.py` from the measured candidate with
family 10's row left at `(1, 4)`). A device of family 11 never matches that row, so the
M6 b cannot tell the kept binary from the one it measured. As the registration asks, the
file is checked by a local build and correctness run and not by a new measurement: run 3
passed at 14:06:49Z on the M5 Max (harness rc=0, the ids in all seven runs, and with the
kept file a family-10 device picks `(1, 4)` from the row where the candidate gave
`(2, 4)`; `local-checks/r29-local/correctness3-kept.log`). The kept stack for the M6 b is
the 21 patches plus this file; nothing is committed or pushed to main by it.

One point is flagged for the operator in Part A: the registered validity sentence names
`old` against `defaults`, where `defaults` is the candidate, so the reference pair is read
on `table` against `old`. That reading was fixed before any measurement; both readings
come from the same logs, and all three jobs are valid under either (the M6 b: +1.939 % on
the fixed reading, +4.098 % on the literal pair).

## The M6 target: what the record holds for the next round (groundwork only, 2026-12-10T15:24:36Z)

The M6 b stands at 73.909 tok/s against the operator's target of 100 on the fixed
protocol (+35.3 %). Nothing is registered for a next round and no job was submitted for
it; the choice of the lever is the operator's. Part B ("Round 31 groundwork",
`record/FLEET.md`) lists what the record already holds:

- the expert GEMVs of the depth-7 step are bound by their work per (expert, token) pair,
  not by bytes read, on the M6 b (round 20: the isolated gate_up time does not fall with
  8x fewer bytes). A kernel that reads each expert once for all its tokens was never
  swept; its inferred upper bound is about +12.5 %;
- the fork's graph-level ops (the remaining port) are bounded by the 10 % of the step
  that the M6 spends in small commands and idle: about +11 %, inferred;
- deeper drafting was measured in round 18 at 9.6-18.3 ms per further draft token on the
  M6 b, which gives an inferred asymptote of 93-105 tok/s at full acceptance: alone it
  does not reach the target, and it changes the depth of the protocol.

The two inferred bounds together reach about 92 tok/s (arithmetic on bounds, not a
measurement). Thread shapes, the exact gate_up kernels and the flash-attention vec
configuration are swept on this device, so no small lever with a recorded basis of +1 %
or more remains in the present kernel design.

The operator chose the order on 2026-12-10T20:12Z: round 31 is the remaining port of the
fork's graph-level ops (`dspark-series`, `slotorder`, `widthlog`, the drafter patches and
their defaults), registered in Part A before any code; round 32 is the shared-read expert
kernel for the batch-8 verify on the M6 b.

Each ported group enters the queue as a claimed gain only with a measured verdict on
the new pin. Nothing is merged to main by this branch.
