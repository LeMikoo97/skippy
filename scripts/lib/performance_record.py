"""Record a performance job and a night's verdict in an MLflow experiment, and read them back.

The view the runs make: every arm's run carries `params.machine_type` and `params.model`, the tag
`arm.role`, and `view.current` on the newest run of its machine type, model and role. Headline
metrics are named `<field>/<point>`, the same on every kind of run, so one chart compares them.

`tracking` is the experiment, as nine calls. `find(key)` returns the `Run` whose `eval.key` tag is
`key`, or None; `get(run_id)` a `Run`; `search(params, tags, without=None)` the `Run`s with those
parameters and tags and none of the tags in `without`. `create(name, tags)` returns a new run's id.
`log(run_id, metrics=(), params=None, tags=None)` takes metrics as (key, value, time in ms, step);
`finish(run_id)` ends a run; `attach(run_id, path)` stores a file or a directory under its name;
`artifact_sha256(run_id, name)` hashes a stored file; `link(run_id)` is the run's address. The
script that owns the MLflow client supplies it; tests supply one in memory.
"""

import hashlib
import json
import math
import statistics
import time
from collections import defaultdict
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path

from .performance_load import METRICS
from .performance_report import HEADLINE

PROGRAM = "inference-baselines"
HOST_FIELDS = ("node", "backend", "gpu", "chip", "os", "os_version", "macos", "kernel", "driver_version",
               "toolkit_version", "metal_working_set_bytes")
STANDINGS = {"verified": "verified", "unaudited": "completed, awaiting audit", "diagnostic": "diagnostic"}
# The roles whose newest run is the view's current one, and those that gain a point on a trend.
CURRENT = ("main", "reference", "branch")
TRENDED = ("main", "reference")
ON_MAIN = (True, "true", "True")
# MLflow keeps a run's description as a tag, and a tag holds a few thousand characters at most.
NOTE_LIMIT = 4500


@dataclass(frozen=True)
class Run:
    """A recorded run as the recorder reads it back."""
    run_id: str
    status: str
    tags: dict
    params: dict
    metrics: dict


def sha256(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def short(sha):
    return (sha or "")[:12]


def numeric(value):
    return isinstance(value, (int, float)) and not isinstance(value, bool) and math.isfinite(value)


def epoch_ms(text):
    try:
        return int(datetime.fromisoformat(str(text).replace("Z", "+00:00")).timestamp() * 1000)
    except ValueError:
        return None


def machine_type(row):
    backend = row.get("backend") or ("metal" if row.get("chip") else "unknown")
    return f'{backend}:{row.get("gpu") or row.get("chip") or "unknown"}'


# Set on a run once its read-back has passed: only such a run counts as recorded.
READ_BACK = "eval.read_back"


def start_run(tracking, key, name, description, tags, parent=None):
    """A new run's id, or None when `key` is already recorded and read back. A run left unfinished,
    or finished but never read back, by an earlier attempt stops the recording: it is inspected,
    never written over."""
    found = tracking.find(key)
    if found is not None:
        if found.status == "FINISHED" and found.tags.get(READ_BACK) == "passed":
            return None
        state = "finished, but its read-back never passed" if found.status == "FINISHED" else found.status
        raise RuntimeError(f"{name} exists as {found.run_id} ({state}); inspect it before recording again")
    every = {"eval.key": key, "eval.program": PROGRAM, "mlflow.note.content": description, **tags}
    if parent:
        every["mlflow.parentRunId"] = parent
    return tracking.create(name, every)


def read_back(tracking, run_id, artifact, expected):
    """The run as the server holds it must be finished, with the metrics just written and, for
    `artifact`, the same bytes."""
    run = tracking.get(run_id)
    wrong = [key for key, value in expected.items() if run.metrics.get(key) != value]
    if run.status != "FINISHED" or wrong:
        raise RuntimeError(f"read-back of {run_id} failed: status {run.status}, metrics differing: {wrong[:5]}")
    if artifact is not None and tracking.artifact_sha256(run_id, Path(artifact).name) != sha256(artifact):
        raise RuntimeError(f"artifact {Path(artifact).name} on {run_id} differs from the local copy")
    tracking.log(run_id, tags={READ_BACK: "passed"})


def role_of(rows, candidate, line):
    """An arm's role in the view, from its first row.

    The candidate is the tracked line, `main`, when it is on main or the job measured the named
    `line`; otherwise it is a `branch`. `reference` is llama.cpp at the candidate's pin. Another
    Skippy arm at the candidate's commit is its A/A copy, `noise`. Beside a candidate that is the
    tracked line, the other commit is the `baseline` it is compared with and llama.cpp at that
    commit's pin is `baseline-reference`: neither is ever current or on a trend, so two commits
    of one line never share a role. Beside a branch, the arm on main is `main`, as it always was."""
    first = rows[0]
    if first["kind"] == "llama-server":
        return "baseline-reference" if first["arm"] == "baseline-reference" else "reference"
    tracked = bool(line) or candidate.get("on_main") in ON_MAIN
    if first["arm"] == "candidate":
        return "main" if tracked else "branch"
    if first["sha"] == candidate["sha"]:
        return "noise"
    if tracked:
        return "baseline"
    return "main" if first.get("on_main") in ON_MAIN else "branch"


def role_label(role, rows, line):
    first, tracked = rows[0], f'Skippy {line or "main"}'
    if role == "branch":
        return f'Skippy PR #{first.get("pull_request") or "?"}'
    if role == "baseline":
        own = first.get("branch") or ("main" if first.get("on_main") in ON_MAIN
                                      else f'PR #{first.get("pull_request") or "?"}')
        return f"Skippy {own} (baseline)"
    return {"reference": "llama-server", "baseline-reference": "llama-server (baseline pin)", "main": tracked,
            "noise": f"{tracked} (A/A copy)"}[role]


def cell_metrics(rows, now):
    """Every measured field per round under detail/, as (key, value, time, step), and each cell's
    median, minimum and maximum."""
    per_round, series = [], defaultdict(list)
    for row in rows:
        for field in METRICS:
            if numeric(row.get(field)):
                key = f'detail/{row["server"]}/{row["point"]}/{field}'
                series[key].append(row[field])
                per_round.append((key, float(row[field]), now, int(row["round"])))
    medians = {}
    for key, values in series.items():
        medians[f"{key}/median"] = float(statistics.median(values))
        medians[f"{key}/min"] = float(min(values))
        medians[f"{key}/max"] = float(max(values))
    return per_round, medians


def headline(medians, yardstick=None):
    """The view's metrics, named <field>/<point> so a chart view puts each field in its own section
    and every kind of run lands in the same chart. With `yardstick`, llama-server's medians in the
    same job, a Skippy arm also carries its median as a ratio of llama-server's."""
    result = {}
    for key, value in medians.items():
        parts = key.split("/")
        if len(parts) != 5 or parts[4] != "median" or parts[3] not in HEADLINE:
            continue
        result[f"{parts[3]}/{parts[2]}"] = value
        reference = (yardstick or {}).get(key)
        if reference:
            result[f"{parts[3]}_vs_llama/{parts[2]}"] = value / reference
    return result


def promote(tracking, run_id, machine, model, role, when_ms, pull_request=""):
    """Mark this run the current one of its machine type, model and role, unless a newer one already is."""
    params = {"machine_type": machine, "model": model}
    if role == "branch":
        params["pull_request"] = pull_request
    others = [run for run in tracking.search(params, {"arm.role": role, "view.current": "true"})
              if run.run_id != run_id]
    newer = [run for run in others if int(run.tags.get("view.when_ms", "0")) > when_ms]
    tracking.log(run_id, tags={"view.when_ms": str(when_ms), "view.current": "false" if newer else "true"})
    for run in [] if newer else others:
        tracking.log(run.run_id, tags={"view.current": "false"})


def append_trend(tracking, machine, model, role, label, job_id, sha, when_ms, values):
    """One long-lived run per machine type, model and role, gaining a point per job at its commit's time."""
    key = f"trend:{machine}:{model}:{role}"
    found = tracking.find(key)
    if found is not None and f"trend.job.{job_id}" in found.tags:
        return
    if found is None:
        run_id = tracking.create(f"trend · {label} · {model} · {machine}", {
            "eval.key": key, "eval.program": PROGRAM, "eval.phase": "trend", "arm.role": role, "view.trend": "true",
            "mlflow.note.content": f"{label} for {model} on {machine}: one point per recorded job, placed at the "
                                   "time of the Skippy commit it measured. Plot a metric against time to see "
                                   "progress."})
        tracking.log(run_id, params={"machine_type": machine, "model": model})
    else:
        run_id = found.run_id
    tracking.log(run_id, metrics=[(name, float(value), when_ms, when_ms // 1000) for name, value in values.items()],
                 tags={f"trend.job.{job_id}": sha})
    tracking.finish(run_id)


def link_ceiling(tracking, machine, model):
    """Each current run's throughput as a fraction of the current ceiling for its machine type and model."""
    params, current = {"machine_type": machine, "model": model}, {"view.current": "true"}
    ceilings = tracking.search(params, {**current, "arm.role": "ceiling"})
    if not ceilings:
        return
    ceiling, now = ceilings[0].metrics, int(time.time() * 1000)
    for run in tracking.search(params, current, without={"arm.role": "ceiling"}):
        tracking.log(run.run_id, metrics=[
            (key.replace("output_tok_s/", "output_tok_s_of_ceiling/"), run.metrics[key] / value, now, 0)
            for key, value in ceiling.items()
            if key.startswith("output_tok_s/") and value and run.metrics.get(key)])


def recorded(tracking, job_id, arms):
    """The runs an earlier recording of this job made, by the keys it gave them."""
    found = {arm: tracking.find(f"job:{job_id}:{arm}") for arm in arms}
    return {"job": tracking.find(f"job:{job_id}").run_id,
            "arms": {arm: run.run_id for arm, run in found.items() if run is not None}}


def record_job(tracking, evidence, label, job_id, standing, line=None, extra=None):
    """One job's rows as a job run, a top-level run per arm and each arm's per-round detail beneath it;
    returns their ids as {"job": id, "arms": {arm: id}}. `label` names the job's files in `evidence`,
    and `extra` is tags for every run. A job already recorded is left as it is.

    A diagnostic job reruns part of the scenario to look inside it: it is recorded but stays out of
    the view's current and trend runs, which a partial job would otherwise replace."""
    evidence, extra = Path(evidence), extra or {}
    rows_file = evidence / f"{label}-rows.jsonl"
    rows = [json.loads(text) for text in rows_file.read_text(encoding="utf-8").splitlines() if text.strip()]
    if not rows:
        raise ValueError(f"{rows_file} has no rows")
    first = rows[0]
    by_arm = defaultdict(list)
    for row in rows:
        by_arm[row["arm"]].append(row)
    models = sorted({row["model"] for row in rows})
    node = first.get("node") or "unknown"
    device = first.get("gpu") or first.get("chip") or "unknown"
    state, diagnostic = STANDINGS[standing], standing == "diagnostic"
    phase = "diagnostic" if diagnostic else "campaign"
    parent = start_run(
        tracking, f"job:{job_id}", f'{", ".join(models)} · {device} · {node} · {job_id}',
        f'JY job {job_id}: Skippy against llama.cpp\'s llama-server on {device} ({node}), models {", ".join(models)}. '
        "Each arm is a top-level run tagged eval.job_run with this run's id; metrics are per server/point, logged "
        "per round, with median, min and max. "
        "Skippy arms also carry their median as a ratio of llama-server's in the same job and cell (vs_llama).",
        {"eval.phase": phase, "eval.execution_state": "completed", "eval.verification_state": state,
         "jy.job_id": job_id, "hardware.node": node, "hardware.device": device, **extra})
    if parent is None:
        return recorded(tracking, job_id, by_arm)
    now = int(time.time() * 1000)
    machine = machine_type(first)
    tracking.log(parent, params={
        **{f"host.{field}": str(first[field]) for field in HOST_FIELDS if first.get(field) is not None},
        "harness": first["harness"], "scenario_sha256": first["scenario_sha256"], "models": ",".join(models),
        "machine_type": machine,
        "model_revisions": ",".join(sorted({f'{row["model"]}@{row["model_revision"]}' for row in rows}))})
    for name in (f"{label}-performance.json", rows_file.name, "plan.json", "summary.md", f"{job_id}-job.json",
                 f"{label}-aiperf.tar.gz", f"{label}-logs"):
        if (evidence / name).exists():
            tracking.attach(parent, evidence / name)

    model = models[0] if len(models) == 1 else None
    viewed = model is not None and not diagnostic
    candidate = by_arm.get("candidate", rows)[0]
    if line and candidate.get("branch") and candidate["branch"] != line:
        raise ValueError(f'the tracked line is {line} but the candidate was measured from branch {candidate["branch"]}')
    line = line or candidate.get("branch")
    when_ms = epoch_ms(candidate.get("committed_at")) or epoch_ms(first.get("started_at")) or now
    computed = {arm: cell_metrics(arm_rows, now) for arm, arm_rows in by_arm.items()}
    arms = {}
    for arm, arm_rows in sorted(by_arm.items()):
        per_round, medians = computed[arm]
        head = arm_rows[0]
        if diagnostic and head["kind"] == "skippy":
            role, title = "diagnostic", f'Skippy {head.get("branch") or short(head["sha"])}'
        else:
            role = role_of(arm_rows, candidate, line)
            title = role_label(role, arm_rows, line)
        # The baseline arm is measured against llama.cpp at its own pin when the job ran it, whatever its role:
        # it is `main` beside a pull request, and a pull request's pin must not move main's trend.
        beside = "baseline-reference" if arm == "baseline" and "baseline-reference" in computed else "reference"
        view = headline(medians, computed.get(beside, (None, {}))[1] if head["kind"] == "skippy" else None)
        child = start_run(
            tracking, f"job:{job_id}:{arm}", f'{title} · {", ".join(models)} · {short(head["sha"])}',
            f'Arm {arm} of JY job {job_id}: {head["kind"]} at {head["sha"]}, on {device} ({node}). '
            "Headline metrics are <field>/<point> medians; detail/ holds every field per round.",
            {"eval.phase": phase, "eval.execution_state": "completed", "eval.verification_state": state,
             "jy.job_id": job_id, "hardware.node": node, "hardware.device": device, "arm.kind": head["kind"],
             "arm.label": arm, "arm.role": role, "eval.job_run": parent, **extra})
        if child is None:
            arms[arm] = tracking.find(f"job:{job_id}:{arm}").run_id
            continue
        arms[arm] = child
        params = {"sha": head["sha"], "kind": head["kind"], "binary_sha256": head.get("binary_sha256") or "",
                  "on_main": str(head.get("on_main")), "pull_request": str(head.get("pull_request") or ""),
                  "machine_type": machine, "model": ",".join(models), "skippy_line": line or "main"}
        tracking.log(child, metrics=[(key, value, now, 0) for key, value in view.items()], params=params)
        # Per-round detail sits one level down, so the chart view of the headline runs is not hundreds of charts.
        detail = start_run(tracking, f"job:{job_id}:{arm}:detail", f'detail · {title} · {short(head["sha"])}',
                           f"Every measured field of arm {arm} in JY job {job_id}, per round (step), with median, "
                           "minimum and maximum.", {"eval.phase": phase, "jy.job_id": job_id, "arm.label": arm},
                           child)
        if detail is not None:
            tracking.log(detail, metrics=per_round + [(key, value, now, 0) for key, value in medians.items()],
                         params=params)
            tracking.finish(detail)
            read_back(tracking, detail, None, dict(list(medians.items())[:20]))
        tracking.finish(child)
        read_back(tracking, child, None, dict(list(view.items())[:20]))
        if viewed and role in CURRENT:
            promote(tracking, child, machine, model, role, when_ms, params["pull_request"])
        if viewed and role in TRENDED:
            append_trend(tracking, machine, model, role, title, job_id, head["sha"], when_ms, view)
    if viewed:
        link_ceiling(tracking, machine, model)
    tracking.finish(parent)
    read_back(tracking, parent, rows_file, {})
    return {"job": parent, "arms": arms}


def night_metrics(report, now):
    """The night's counts, and each compared cell as `vs_previous/<lane>/<field>/<point>`: tonight's
    commit as a ratio of the baseline that reads above 1 when Skippy is better, so latencies are
    inverted. On a noise night the two arms are one commit and the same ratio is `spread/...`."""
    family = "spread" if report["mode"] == "noise" else "vs_previous"
    metrics = [(name, float(value), now, 0) for name, value in report["totals"].items()]
    for lane in report["lanes"]:
        for found in lane["cells"]:
            baseline, candidate = found["arms"]["baseline"]["median"], found["arms"]["candidate"]["median"]
            ratio = candidate / baseline if HEADLINE[found["metric"]] == "higher" else baseline / candidate
            metrics.append((f'{family}/{lane["id"]}/{found["metric"]}/{found["point"]}', ratio, now, 0))
    return metrics


def night_note(log, links):
    """The night's description: its log, then its recorded jobs. A log longer than a description
    can hold is cut at a line, and says the whole of it is attached."""
    tail = "\n## Recorded jobs\n\n" + "\n".join(links) + "\n" if links else ""
    if len(log) + len(tail) <= NOTE_LIMIT:
        return log + tail
    cut = "\nThe rest of this log is in the attached nightly.md.\n"
    head = log[:max(0, NOTE_LIMIT - len(tail) - len(cut))]
    return head[:head.rfind("\n") + 1] + cut + tail


def record_night(tracking, report, log, files, run, jobs):
    """The night's verdict as a run of its own: its counts and cells as metrics, its log as the
    description, and the record and the whole log attached. `run` is the workflow run's url, id
    and attempt; `jobs` maps a lane to its job run, which the description links."""
    totals, noise = report["totals"], report["mode"] == "noise"
    outcome = "noise" if noise else "regressed" if totals["regressions"] else "clean"
    against = "itself" if noise else short(report["baseline"])
    note = night_note(log, [f"- {lane}: {tracking.link(run_id)}" for lane, run_id in sorted(jobs.items())])
    night = start_run(
        tracking, f'nightly:{run["id"]}:{run["attempt"]}', f'nightly · Skippy main {short(report["candidate"])} '
        f"against {against}", note,
        {"eval.phase": "nightly", "eval.execution_state": "completed",
         "eval.verification_state": "requires review" if totals["unverified"] else "verified",
         "eval.trigger": "nightly", "nightly.outcome": outcome, "nightly.candidate": report["candidate"],
         "nightly.baseline": report["baseline"], "ci.run": run["url"]})
    if night is None:
        return tracking.find(f'nightly:{run["id"]}:{run["attempt"]}').run_id
    now = int(time.time() * 1000)
    metrics = night_metrics(report, now)
    tracking.log(night, metrics=metrics, params={
        "candidate": report["candidate"], "baseline": report["baseline"], "mode": report["mode"],
        "lanes": ",".join(lane["id"] for lane in report["lanes"])})
    for path in files:
        tracking.attach(night, path)
    tracking.finish(night)
    read_back(tracking, night, files[0], {name: value for name, value, _, _ in metrics[:20]})
    return night
