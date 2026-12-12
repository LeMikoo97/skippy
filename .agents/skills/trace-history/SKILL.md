---
name: trace-history
description: Use before proposing or building an inference performance fix — find the earlier run whose traces match the question, turn them into a step cost model with scripts/trace-compare.py, attribute the time, write down the predicted gain, and only then measure.
---

# Choose a performance fix from earlier traces

A comparison job takes hours on a lab machine. The traces of runs that already
exist usually say where the time goes and what a fix could be worth. Work in
this order: look, model, attribute, predict, measure. Each step below says what
to run and what to write down.

## 1. Look before launching

- A comparison job leaves `performance.json` (per-round values and ranges for
  every arm and load point), `aiperf.tar.gz` (per-request AIPerf exports) and,
  from its traced pass, `traces.tar.gz` with one
  `<model>-<server>.otlp.jsonl` per server. The traced pass is one extra round
  of the candidate arm, so a trace of `main` or of llama-server may not exist:
  llama-server has no spans at all.
- Fetch them from the external JY comparison job's artifacts by job id (the
  comparison job and its MLflow tracking live outside this repository, separate
  from `ci/INFERENCE_QUALIFICATION.md`). The investigation's run folder and the
  shared MLflow experiment `"Skippy vs llama.cpp — inference baselines"` index
  them: each machine type and model has runs for the roles `ceiling`,
  `reference` and `main`, and MLflow counts the recorded traces per machine
  type (zero means the trace pass was never recorded).
- Match the question before using a run. All of these must agree, or the
  difference must be stated: model and quantisation, machine type (GB10 CUDA
  and Apple Metal differ, see section 2), load point (the server name:
  `lanes1`, `lanes4`, `lanes16-pool32k`, `lanes4-pool16k`, `lanes4-pool32k`),
  the arm, and the commit. Write down the job id, commit, arm and number of
  traced rounds you used.
- If no run matches, say what is missing, and launch only the smallest job
  that fills the gap.

## 2. Turn a trace into a step cost model

```sh
python3 scripts/trace-compare.py steps traces.tar.gz --point qwen35-4b-lanes4
python3 scripts/trace-compare.py requests traces.tar.gz --point qwen35-4b-lanes4
```

`steps` groups the scheduler steps by kind (decode-only, mixed, prompt-only),
decode rows, prompts, prompt tokens and context depth, and fits wall
milliseconds per step to these terms:

| term | what it is |
|---|---|
| `fixed` | paid once per step, whatever it carries |
| `per_row` | each decode row in the step |
| `per_row_per_1k_context` | each decode row, for every 1,000 tokens of context depth. Depth is rebuilt per step (`attach_context()`) as the mean context across all requests live at step start (`first_token <= step.start < last_token`), not only the rows selected for that step, from each prompt's length plus tokens emitted before the step; when live requests differ in depth it may differ from the selected rows' mean |
| `per_prompt_token` | each prompt token in the step |
| `per_prompt` | each prompt in the step, whatever its length. Where no step carries more than one prompt it means "a prompt is present" |
| `mixed`, `mixed_per_row` | extra cost of a step that carries both prompt and decode work, and per decode row. Judge savings from `mixed + mixed_per_row * rows` against the avoided second `fixed` cost: negative `mixed` alone is not savings (on the GB10 example at 16 rows, `-2.4 + 1.17 * 16 = 16.32 ms` exceeds `13.6 ms` `fixed`) |
| `per_extra_microbatch` | each micro-batch beyond the first (`--microbatch`, default 512 tokens over `decode_rows + prompt_tokens`): e.g. a 517-token prompt step took 120 ms against 104 ms for 509 tokens |

A term the trace never varies is printed as "not estimated"; do not fill it in
from memory. Read the residual p95 and the number of steps with more than one
prompt before trusting `per_prompt`. Fit each backend separately. For Qwen3.5
4B Q4_K_M, a trace of a GB10 and of an Apple M5 Pro gave:

| term (ms) | GB10 (CUDA) | M5 Pro (Metal) |
|---|---|---|
| fixed | 13.6 | 13.6 |
| per decode row | 0.8 to 0.9 | 1.2 to 1.3 |
| per row per 1k context | 0.10 | 0.11 |
| per prompt token | 0.19 | 0.43 to 0.47 |
| per prompt | 2.8 to 4.0 | 10.5 to 12.9 |
| mixed step | -2.4 plus 1.17 per row | +3.6 plus 0.70 per row |

These are examples of the size and the spread, not constants. Fit your own.

## 3. Attribute the time before choosing a fix

- Host against GPU. `steps` prints wall, GPU (`skippy.gpu.execute_ms`) and
  `host p50` (wall minus measured GPU execution) per group, and the mean time of
  each host span per step. Host spans nest, so do not add their rows; GPU queue
  and wait time is separate from measured GPU execution and stays in the
  `wall - gpu_ms` residual, so treat that residual as wall time outside measured
  GPU execution rather than pure host work. On the GB10, 3.69 ms of a prompt's
  4.02 ms was GPU execution and about 0.4 ms was outside measured GPU
  execution. On Metal the host work per prompt step is larger (cache and
  checkpoint operations 1.57 ms against 0.15).
- Per request, not only aggregate throughput. `requests` (and `steps`) skips the
  first 2 warm-up token-bearing requests by default (`--skip-requests 2`), and
  Markdown tables print at most 25 rows (`--limit 25`); pass `--limit` or
  `--skip-requests` to change them, or `--json` when all computed rows are
  needed. `requests` prints, per request,
  the admission span, the wait before its first prompt step and prompt steps
  before its first token when `stage.scheduler_feature_iteration` carries OTLP
  span links to the request, the stall while generating (time in gaps where a
  step carried someone's prompt work), the longest gap between tokens, the
  first token and the prefix cache hit. When a trace has no per-request step
  links, `requests` withholds per-request `wait_ms` and `prompt_steps` and
  reports arrival-to-first-token window estimates (`window wait est ms`,
  `window prompt steps (est)`) instead; on concurrent traces those window
  columns can count another request's prefill and must not be mistaken for the
  request's own scheduler wait. Two policies with the same tokens per
  second can differ in stall and first token: four short prompts on four
  lanes took 441 ms of stall per request and a first token of 283 ms when
  served one after another, and 0 ms of stall and 445 ms when served
  together.
- Decide what the cost is made of. N prompts in one step pay the per-prompt
  cost N times and the fixed cost once. On the GB10 four 7-token tails in one
  step took 27.1 ms, against 17.5 ms for one alone. On Metal the per-prompt
  cost is about as large as the fixed one, so grouping saves little: four
  tails took 62 ms together against 78 ms apart.
- Use `compare` to see where two runs differ before reading either in detail:

```sh
python3 scripts/trace-compare.py compare runA/ runB/ --suffix-b=-arrival --name-a default --name-b arrival
```

## 4. Predict before building

1. For each candidate fix, name the step group it changes and take from
   `steps` how many steps of that group the run has and its share of the
   wall time.
2. Estimate the milliseconds it saves per step from the model terms or from
   the group medians, and multiply by how often it happens. Convert it into
   the metrics that are judged: tokens per second, first token p50, between
   tokens p50.
3. Rank the candidates by that product. Build the top one, or say why not.
4. Write the prediction down where the later measurement will be read, in the
   change's description: trace used (job, commit, arm), group, milliseconds
   per step, steps, predicted change per metric and load point, and whether
   each figure is measured or inferred. After the measurement, put the result
   beside it. A gap between them is a finding; refit from the new trace.

## 5. Known traps

- **A reference cell with few steps.** A mixing cost is the mixed step minus
  a decode step minus a prompt-only step of the same size. One table took its
  prompt-only reference for 256 to 511 tokens from 5 steps (75.3 ms), when
  the neighbouring prompt-only steps put 384 tokens near 83 ms. That made
  the cost of mixing a 384-token chunk +13.25 ms beside 2 to 4 rows and
  +19.55 ms beside 9 to 16; against 83 ms it is about +5.9 and +12.2, so
  both were about 7 ms too high. Withhold a delta when either reference has
  under 10 steps.
- **One seed, one round.** An online fit of the per-row cost on a stream of
  constant 4 decode rows gave -0.31 ms for one random seed, and anything from
  -2.44 to +4.32 ms over 40 seeds. Measured numbers from one round are the
  same: a change of under about 3% from one round is no signal. A loss of 3.69% in
  tokens per second on three rounds with separated ranges was +0.38% on five
  rounds. The traced pass is also one round, and its figures need not match
  the measured rounds: a mean first token of 1,368 ms in the traced round
  against a p50 of 770 ms over five measured rounds.
- **The noisy load point.** `lanes16-pool32k` at 4,096 tokens of shared
  prefix (16 lanes) has a between-token p50 that moves 11.6% to 25.6% from
  round to round on `main` alone on the GB10. Judge that point by tokens per
  second and first token, not by between tokens.
- **A policy that looks better on stall can lose cache hits.** Grouping
  arrivals into waves cut stall per request from 3,075 ms to 16 ms at
  `lanes16-pool32k` with the shared prefix, and found 0 cache hits in 34
  requests against 13 for the default. The likely cause, not measured: waves
  start the requests that share a prefix together, before any of them has
  stored the 4,096-token checkpoint. Its tokens per second was +15.9% against
  `main`, where the default's was +51%. Read the hits and
  the first token beside the stall.

## 6. Then measure

Run the external JY comparison job (outside `ci/INFERENCE_QUALIFICATION.md`):
the candidate, `main` and llama-server, five rounds per load point. Classify
each cell against llama-server (where llama-server answers) and `main`:

- **Fails** if tokens per second is below llama-server's or first token p50 is
  later than llama-server's, where llama-server answers (even when beating
  `main`).
- Otherwise (llama-server bar met or unanswered), classify against `main`:
  - **Passes** when no more than 1% worse than `main`: if the five-round ranges
    do not overlap, it passes cleanly; if they overlap, it passes as within
    noise without a rerun.
  - **Rerun once** with five more rounds when more than 1% worse than `main`
    and the five-round ranges overlap: if the combined ranges still overlap,
    record the cell as **within noise** (non-failing); if they separate and the
    cell remains more than 1% worse, it **fails** (if it moves to at most 1%
    worse, it **passes** as above).
  - **Fails** when more than 1% worse than `main` and the five-round ranges do
    not overlap.

Report the measured figures beside the prediction from section 4, say which
cells moved and which did not, and keep the job's artifacts with the trace
pass. A performance claim still needs the evidence `AGENTS.md` asks for.
