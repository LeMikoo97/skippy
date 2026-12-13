"""Plan the nightly comparison of main with the commit the last successful nightly measured, and
say where Skippy regressed between them."""

import re

from .ci_artifacts import read_json
from .inference_markdown import plain, sha, table
from .performance_audit import audit
from .performance_backends import BACKENDS
from .performance_plan import MAX_ROUNDS, NODE, ROOT, SHA, count, models, scenario
from .performance_report import HEADLINE, TITLES, TOLERANCE, classify, llama_change, summarize
from .performance_report import cell as rounds_text
from .performance_report import verdict as described

NIGHTLY = ROOT / "ci/inference-performance-nightly.json"
WORKFLOW = "inference-performance-nightly.yml"
# A lane's id names its evidence artifact, so it is lower-case words joined by dashes.
LANE = re.compile(r"[a-z0-9]+(?:-[a-z0-9]+)*")
LANE_FIELDS = {"id", "backend", "node", "model"}
# What a night compares. `commits`: main against the last successful nightly's commit. `noise`: main
# against itself, the first night or when asked, which measures the spread of two equal builds.
# `unchanged`: main has not moved since the last successful nightly, so nothing is measured.
MODES = ("commits", "noise", "unchanged")


def lanes():
    """The checked lanes: each is one model on one pinned node, and no node is in two lanes. Two jobs
    on one node would queue behind each other inside a single controller's deadline, and a job of
    several models is recorded without its place in the results' history."""
    value = read_json(NIGHTLY)
    if (type(value) is not dict or set(value) != {"schema_version", "rounds", "lanes"}
            or value["schema_version"] != 1 or type(value["lanes"]) is not list or not value["lanes"]):
        raise ValueError("invalid nightly performance lanes")
    rounds = count(value["rounds"], "rounds")
    if rounds > MAX_ROUNDS:
        raise ValueError(f"at most {MAX_ROUNDS} rounds fit the job's time budget")
    ids, pinned, result = set(), set(), []
    for lane in value["lanes"]:
        if type(lane) is not dict or not LANE_FIELDS <= set(lane) <= LANE_FIELDS | {"servers", "trace"}:
            raise ValueError("a nightly lane names its id, backend, node and model")
        name, backend, node, model = (lane[field] for field in ("id", "backend", "node", "model"))
        if type(name) is not str or not LANE.fullmatch(name) or name in ids:
            raise ValueError(f"nightly lane ids are distinct lower-case words joined by dashes: {name!r}")
        if type(backend) is not str or backend not in BACKENDS:
            raise ValueError(f"{name}: unknown backend {backend!r}; the table holds {', '.join(sorted(BACKENDS))}")
        if type(node) is not str or not NODE.fullmatch(node) or node in pinned:
            raise ValueError(f"{name}: a lane pins one JY node that no other lane uses")
        if type(model) is not str:
            raise ValueError(f"{name}: a lane measures one pinned model")
        servers, trace = lane.get("servers"), lane.get("trace", False)
        if servers is not None:
            if type(servers) is not list or not all(type(server) is str for server in servers):
                raise ValueError(f"{name}: servers is a list of scenario server ids")
            scenario(servers)
        if type(trace) is not bool:
            raise ValueError(f"{name}: trace must be true or false")
        ids.add(name)
        pinned.add(node)
        result.append({"id": name, "backend": backend, "node": node, "model": models([model])[0],
                       "servers": servers, "trace": trace, "rounds": rounds})
    return result


def matrix(lane_list):
    """The lanes as the strategy matrix of the workflow's measuring job, one call of the
    performance workflow each."""
    return {"include": [{**lane, "servers": ",".join(lane["servers"] or [])} for lane in lane_list]}


def previous(runs, current):
    """The commit the last successful nightly measured: its head on main. `runs` is GitHub's list
    of this workflow's runs, newest first; `current` is the run asking."""
    for run in runs:
        if (run.get("id") != current and run.get("conclusion") == "success"
                and run.get("head_branch") == "main" and run.get("event") in {"schedule", "workflow_dispatch"}
                and SHA.fullmatch(run.get("head_sha") or "")):
            return run["head_sha"]
    return None


def compared(candidate, found, rebaseline):
    """(baseline, mode) for tonight's `candidate`, given the commit `found` by `previous`."""
    if not SHA.fullmatch(candidate):
        raise ValueError("the nightly measures an immutable 40-digit commit")
    if rebaseline or found is None:
        return candidate, "noise"
    return found, "unchanged" if found == candidate else "commits"


def evidence(root, lane_list, run):
    """Each lane's evidence directory under `root`, from the newest attempt that uploaded one: a
    rerun of the lanes that failed keeps the earlier attempt's artifacts for those that passed."""
    found = {}
    for lane in lane_list:
        prefix = f'inference-performance-{lane["id"]}-{run}-'
        attempts = [(int(path.name[len(prefix):]), path) for path in (root.iterdir() if root.is_dir() else ())
                    if path.is_dir() and path.name.startswith(prefix) and path.name[len(prefix):].isdigit()]
        if attempts:
            found[lane["id"]] = max(attempts)[1]
    return found


def worse(metric, percent):
    """A change as percent worse: throughput that fell and latency that rose both come out positive."""
    return -percent if HEADLINE[metric] == "higher" else percent


def cells(record, mode):
    """Every headline cell that tonight's commit and the baseline both measured, with its state.

    `regressed`: the candidate is worse by more than the shared tolerance and none of its rounds
    reaches the baseline's. `improved` is the same the other way. `uncertain`: past the tolerance
    with overlapping rounds, which counts as neither. `within`: inside the tolerance. On a noise
    night both arms are one commit, so every cell is `noise`, whatever it measured.

    A regression is llama.cpp's when the pin moved and `llama-server` lost as much at that cell,
    to within the tolerance; otherwise it is Skippy's. A cell an arm did not measure is left
    out: an unmeasured cell is never reported as a regression."""
    result = []
    for row in summarize(record["samples"]):
        delta = row["candidate_vs_baseline"]
        if row["metric"] not in HEADLINE or delta is None:
            continue
        metric, arms = row["metric"], row["arms"]
        moved = classify(metric, arms["candidate"]["median"], arms["baseline"]["median"])
        if mode == "noise":
            state = "noise"
        elif moved == "passed":
            state = "within"
        else:
            state = "uncertain" if delta["ranges_overlap"] else moved
        llama, owner = row["reference_vs_baseline_reference"], None
        if state == "regressed":
            inherited = (llama is not None and not llama["ranges_overlap"]
                         and classify(metric, arms["reference"]["median"],
                                      arms["baseline-reference"]["median"]) == "regressed"
                         and worse(metric, delta["percent"]) - worse(metric, llama["percent"])
                         <= float(TOLERANCE) * 100)
            owner = "llama.cpp" if inherited else "skippy"
        result.append({"model": row["model"], "server": row["server"], "point": row["point"], "metric": metric,
                       "state": state, "owner": owner, "percent": delta["percent"],
                       "ranges_overlap": delta["ranges_overlap"],
                       "llama_percent": None if llama is None else llama["percent"],
                       "arms": arms, "rejected": row["rejected"],
                       "change": described(row), "llama_change": llama_change(row)})
    return result


def lane_report(lane, directory, candidate, baseline, mode):
    """One lane's job: what its evidence checks found, and how tonight's commit compares in
    each cell. A lane without a finished job has a check that says so and no cells."""
    report = {**{field: lane[field] for field in ("id", "backend", "node", "model")},
              "job": None, "host": None, "cells": []}
    if directory is None or not (directory / "plan.json").is_file():
        return {**report, "checks": ["its job was not planned, or its evidence was not uploaded"]}
    plan = read_json(directory / "plan.json")
    ledger = read_json(directory / "jobs.json") if (directory / "jobs.json").is_file() else []
    report["job"] = ledger[0] if ledger else None
    measured = directory / f'{plan["jobs"][0]["label"]}-performance.json'
    if not measured.is_file():
        return {**report, "checks": ["its job did not finish, so there is nothing to compare"]}
    record = read_json(measured)
    commits = {arm["label"]: arm["sha"] for arm in plan["arms"]}
    checks = audit(plan, record, lane["node"])
    if (commits.get("candidate"), commits.get("baseline"), plan["models"]) != (candidate, baseline, [lane["model"]]):
        checks.insert(0, "its plan is not tonight's commits and this lane's model")
    host = record.get("host") or {}
    return {**report, "host": host.get("gpu") or host.get("chip"), "checks": checks, "cells": cells(record, mode)}


def night(candidate, baseline, mode, lane_reports):
    """The night's record: every lane, and the counts its verdict and its log are made from."""
    every = [found for lane in lane_reports for found in lane["cells"]]

    def having(state, owner=None):
        return sum(1 for found in every if found["state"] == state and owner in (None, found["owner"]))

    totals = {"lanes": len(lane_reports), "unverified": sum(1 for lane in lane_reports if lane["checks"]),
              "cells": len(every), "regressions": having("regressed", "skippy"),
              "llama_regressions": having("regressed", "llama.cpp"), "improvements": having("improved"),
              "uncertain": having("uncertain")}
    return {"schema_version": 1, "candidate": candidate, "baseline": baseline, "mode": mode,
            "lanes": lane_reports, "totals": totals}


def changed(report, state, headers, columns):
    """A table of the cells in `state`, largest change first, or nothing when there are none."""
    pairs = sorted(((lane, found) for lane in report["lanes"] for found in lane["cells"] if found["state"] == state),
                   key=lambda pair: -abs(pair[1]["percent"]))
    if not pairs:
        return []
    return table(["Lane", "Host", "Model", "Point", "Metric", "Previous", "Tonight", *headers],
                 [[plain(lane["id"]), plain(lane["host"] or "unknown"), plain(found["model"]), plain(found["point"]),
                   TITLES[found["metric"]][0],
                   rounds_text(found["arms"]["baseline"], found["rejected"].get("baseline", 0)),
                   rounds_text(found["arms"]["candidate"], found["rejected"].get("candidate", 0)),
                   *(column(found) for column in columns)] for lane, found in pairs])


def markdown(report):
    """The night's log: what was compared, where Skippy regressed and improved, and whether each
    lane's evidence held. It names no service outside this repository, since it is public."""
    totals, candidate = report["totals"], sha(report["candidate"])
    lines = ["# Nightly inference performance", ""]
    if report["mode"] == "noise":
        lines += [f"{candidate} against itself: an A/A run. Both arms are one commit, so what differs below is "
                  "the spread of two equal builds on each machine, not a change.", ""]
    else:
        lines += [f'{candidate} against {sha(report["baseline"])}, the commit the last successful nightly '
                  "measured, each beside `llama-server` at its own llama.cpp pin.", "",
                  f'**{totals["regressions"]} regressions in Skippy**, {totals["llama_regressions"]} in llama.cpp, '
                  f'{totals["improvements"]} improvements, and {totals["uncertain"]} past the tolerance with '
                  f'overlapping rounds, across {totals["cells"]} cells on {totals["lanes"]} lanes.', "",
                  f"A cell is regressed or improved when its medians differ by more than {float(TOLERANCE):.0%} and "
                  "no round of one arm reaches the other's. A regression is llama.cpp's when the pin moved and "
                  "`llama-server` lost as much at that cell.", ""]
    regressions = changed(report, "regressed", ["Change", "llama.cpp change", "Whose"],
                          [lambda found: found["change"], lambda found: found["llama_change"],
                           lambda found: "llama.cpp" if found["owner"] == "llama.cpp" else "Skippy"])
    if regressions:
        lines += ["## Regressions", "", "Median (min–max, n) over the rounds.", "", *regressions, ""]
    improvements = changed(report, "improved", ["Change"], [lambda found: found["change"]])
    if improvements:
        lines += ["## Improvements", "", *improvements, ""]
    if report["mode"] == "noise":
        spread = changed(report, "noise", ["Difference"], [lambda found: f'{found["percent"]:+.2f}%'])
        lines += ["## Spread of two equal builds", "", *(spread or ["No cell was measured by both arms."]), ""]
    lines += ["## Evidence", "", "A lane's cells are like for like only when its checks held.", "",
              *table(["Lane", "Node", "Model", "Job", "Checks"],
                     [[plain(lane["id"]), plain(lane["node"]), plain(lane["model"]), plain(lane["job"] or "none"),
                       plain("; ".join(lane["checks"])) if lane["checks"] else "held"]
                      for lane in report["lanes"]])]
    return "\n".join(lines) + "\n"


def verdict(mode, results, totals=None):
    """(passed, sentence) for the night, from each workflow job's result by name and the report's
    counts. A night that measured nothing because main has not moved passes. A lane that did not
    finish, evidence that did not hold, a regression in Skippy and a night left unrecorded each
    fail it, so the baseline stays at the last commit that passed and was recorded."""
    if results.get("plan") != "success" or mode not in MODES:
        return False, "The nightly plan did not succeed."
    if mode == "unchanged":
        return True, "main has not moved since the last successful nightly, so nothing was measured."
    if results.get("measure") != "success":
        return False, "A lane did not finish measuring."
    if results.get("report") != "success" or totals is None:
        return False, "The night's evidence was not checked and compared."
    if totals["unverified"]:
        return False, f'The evidence checks did not hold on {totals["unverified"]} lane(s).'
    if totals["regressions"]:
        return False, f'Skippy regressed at {totals["regressions"]} cell(s) since the last successful nightly.'
    if results.get("record") != "success":
        return False, "The night was measured but not recorded."
    if results.get("publish") != "success":
        return False, "The night was measured but its Hugging Face card was not published."
    if mode == "noise":
        return True, "The A/A run finished; the next nightly compares with this commit."
    return True, "No regression in Skippy since the last successful nightly."
