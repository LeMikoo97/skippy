"""Plan the nightly comparison of main with the commit the last successful nightly measured, and
say where Skippy regressed between them."""

from decimal import Decimal
import json
import math
from pathlib import Path
import re
import statistics

from . import inference_noise_band
from .ci_artifacts import read_json
from .inference_markdown import plain, sha, table
from .performance_audit import audit
from .performance_backends import BACKENDS
from .performance_plan import COMPONENT, MAX_ROUNDS, NODE, ROOT, SHA, count, models, scenario
from .performance_report import HEADLINE, TITLES, TOLERANCE, classify, llama_change, summarize
from .performance_report import cell as rounds_text
from .performance_report import verdict as described

NIGHTLY = ROOT / "ci/inference-performance-nightly.json"
NOISE = ROOT / "ci/inference-performance-noise.json"
WORKFLOW = "inference-performance-nightly.yml"
# A lane's id names its evidence artifact, so it is lower-case words joined by dashes.
LANE = re.compile(r"[a-z0-9]+(?:-[a-z0-9]+)*")
LANE_FIELDS = {"id", "backend", "model"}
LANE_OPTIONAL = {"node", "nodes", "hardware", "servers", "trace"}
NOISE_FIELDS = {"schema_version", "unit", "source", "notes", "exact", "nodes", "hardware", "backends"}
EXACT_FIELDS = {"node", "model", "point", "metric", "tolerance_pct"}
# What a night compares. `commits`: main against the last successful nightly's commit. `noise`: main
# against itself, the first night or when asked, which measures the spread of two equal builds.
# `unchanged`: main has not moved since the last successful nightly, so nothing is measured.
MODES = ("commits", "noise", "unchanged")
RECEIPT_OUTCOMES = {
    "audit_pass": "audit_pass",
    "pass": "audit_pass",
    "audit pass": "audit_pass",
    "audit_fail": "audit_fail",
    "fail": "audit_fail",
    "audit fail": "audit_fail",
    "no_audit": "no_audit",
    "no audit": "no_audit",
    "no_answer": "no_answer",
    "unanswered": "no_answer",
    "no answer": "no_answer",
}


def _reject_duplicate_keys(pairs):
    result = {}
    for key, value in pairs:
        if key in result:
            raise ValueError(f"duplicate JSON key in noise config: {key!r}")
        result[key] = value
    return result


def _validate_non_empty_text(value, where):
    if type(value) is not str or not value.strip():
        raise ValueError(f"{where} must be a non-empty string")
    return value


def _validate_pct(value, where):
    if type(value) not in (int, float) or not math.isfinite(value) or value < 0:
        raise ValueError(f"{where} must be a finite non-negative percentage")
    return Decimal(str(value)) / Decimal(100)


def _validate_metrics(metrics, where):
    if type(metrics) is not dict or not metrics:
        raise ValueError(f"{where} must map at least one headline metric")
    parsed = {}
    for metric, value in metrics.items():
        if metric not in HEADLINE:
            raise ValueError(f"{where}: unknown headline metric {metric!r}")
        parsed[metric] = _validate_pct(value, f"{where}.{metric}")
    return parsed


def _validate_provenance(entry, where, optional_fields=()):
    for field in ("source", "notes", *optional_fields):
        if field in entry:
            _validate_non_empty_text(entry[field], f"{where}.{field}")


def parse_noise_config(value):
    """Validate and normalize empirical noise floors into exact, node, hardware, and backend lookup maps."""
    if (type(value) is not dict or set(value) != NOISE_FIELDS or value["schema_version"] != 1
            or value["unit"] != "percent"):
        raise ValueError("invalid nightly noise floor config")
    _validate_non_empty_text(value["source"], "source")
    _validate_non_empty_text(value["notes"], "notes")
    if (type(value["exact"]) is not list or type(value["nodes"]) is not dict
            or type(value["hardware"]) is not dict or type(value["backends"]) is not dict):
        raise ValueError("noise floor config requires list exact and object nodes/hardware/backends")

    exact = {}
    for index, entry in enumerate(value["exact"]):
        where = f"exact[{index}]"
        if type(entry) is not dict or not EXACT_FIELDS <= set(entry) <= EXACT_FIELDS | {"source", "notes"}:
            raise ValueError(f"{where} must define node, model, point, metric, and tolerance_pct")
        _validate_provenance(entry, where)
        node, model, point, metric = (entry[field] for field in ("node", "model", "point", "metric"))
        if type(node) is not str or not NODE.fullmatch(node):
            raise ValueError(f"{where}.node must be a valid node name: {node!r}")
        if type(model) is not str or not COMPONENT.fullmatch(model):
            raise ValueError(f"{where}.model must be a valid model id: {model!r}")
        if type(point) is not str or not COMPONENT.fullmatch(point):
            raise ValueError(f"{where}.point must be a valid point id: {point!r}")
        if metric not in HEADLINE:
            raise ValueError(f"{where}.metric unknown: {metric!r}")
        key = (node, model, point, metric)
        if key in exact:
            raise ValueError(f"duplicate exact noise floor key: {key!r}")
        exact[key] = _validate_pct(entry["tolerance_pct"], f"{where}.tolerance_pct")

    nodes = {}
    for node, entry in value["nodes"].items():
        where = f"nodes[{node!r}]"
        if type(node) is not str or not NODE.fullmatch(node):
            raise ValueError(f"invalid node key in noise floor config: {node!r}")
        if (type(entry) is not dict or "metrics" not in entry
                or not set(entry) <= {"backend", "hardware", "source", "notes", "metrics"}):
            raise ValueError(f"{where} has invalid fields")
        if "backend" in entry and entry["backend"] not in BACKENDS:
            raise ValueError(f"{where}.backend unknown: {entry['backend']!r}")
        _validate_provenance(entry, where, optional_fields=("hardware",))
        nodes[node] = _validate_metrics(entry["metrics"], f"{where}.metrics")

    hardware = {}
    for hw, entry in value["hardware"].items():
        where = f"hardware[{hw!r}]"
        _validate_non_empty_text(hw, where)
        if (type(entry) is not dict or "metrics" not in entry
                or not set(entry) <= {"backend", "source", "notes", "metrics"}):
            raise ValueError(f"{where} has invalid fields")
        if "backend" in entry and entry["backend"] not in BACKENDS:
            raise ValueError(f"{where}.backend unknown: {entry['backend']!r}")
        _validate_provenance(entry, where)
        hardware[hw] = _validate_metrics(entry["metrics"], f"{where}.metrics")

    backends = {}
    for backend, entry in value["backends"].items():
        where = f"backends[{backend!r}]"
        if backend not in BACKENDS:
            raise ValueError(f"unknown backend in noise floor config: {backend!r}")
        if (type(entry) is not dict or "metrics" not in entry
                or not set(entry) <= {"source", "notes", "metrics"}):
            raise ValueError(f"{where} has invalid fields")
        _validate_provenance(entry, where)
        backends[backend] = _validate_metrics(entry["metrics"], f"{where}.metrics")

    return {"exact": exact, "nodes": nodes, "hardware": hardware, "backends": backends}


def load_noise_config(path=NOISE):
    """Load and strictly validate the noise floor configuration, failing closed on duplicate keys."""
    text = Path(path).read_text(encoding="utf-8")
    raw = json.loads(text, object_pairs_hook=_reject_duplicate_keys)
    return parse_noise_config(raw)


def _resolved_noise_config(noise_config):
    if noise_config is None:
        return load_noise_config()
    if "schema_version" in noise_config:
        return parse_noise_config(noise_config)
    return noise_config


def effective_tolerance(noise_config, node, backend, model, point, metric, series_changes=None, *, hardware=None):
    """Resolve effective tolerance: max(TOLERANCE, calibrated_floor, dynamic_band) and its source.

    Calibrated floor lookup order: exact -> nodes -> hardware -> backends -> TOLERANCE.
    """
    config = _resolved_noise_config(noise_config)
    hw_map = config.get("hardware", {})
    if node is not None and (node, model, point, metric) in config["exact"]:
        calibrated = config["exact"][(node, model, point, metric)]
        source = f"exact:{node}:{model}:{point}:{metric}"
    elif node is not None and node in config["nodes"] and metric in config["nodes"][node]:
        calibrated = config["nodes"][node][metric]
        source = f"node:{node}:{metric}"
    elif hardware is not None and hardware in hw_map and metric in hw_map[hardware]:
        calibrated = hw_map[hardware][metric]
        source = f"hardware:{hardware}:{metric}"
    elif backend is not None and backend in config["backends"] and metric in config["backends"][backend]:
        calibrated = config["backends"][backend][metric]
        source = f"backend:{backend}:{metric}"
    else:
        calibrated = TOLERANCE
        source = "global:TOLERANCE"

    if calibrated < TOLERANCE:
        floor = TOLERANCE
        source = "global:TOLERANCE" if source == "global:TOLERANCE" else f"global:TOLERANCE (floor over {source})"
    else:
        floor = calibrated

    if series_changes:
        changes = [Decimal(str(item)) for item in series_changes]
        band = inference_noise_band.noise_band(changes, floor)
        if band["band"] is not None:
            dynamic = Decimal(str(band["band"]))
            if dynamic > floor:
                return dynamic, f"noise_band:{band['changes']}changes (floor {source})"
    return floor, source


def extract_nightly_history(prior_reports):
    """Derive same-host series changes and machine-invariant prior Skippy regressions.

    `prior_reports` is newest-first prior `nightly.json` records.
    - `series_changes` keys consecutive relative changes by `(lane_id, ran_on, model, server, point, metric)`
      so absolute levels from two different physical hosts are never mixed into one noise band.
    - `previous_regressions` keys Skippy `regressed`/`unconfirmed` cells from the immediately preceding
      nightly by `(lane_id, model, server, point, metric)` because within-run interleaved A/B is
      machine-invariant.
    """
    series_changes, previous_value = {}, {}
    for report in reversed(prior_reports[:inference_noise_band.NOISE_RUNS]):
        for lane in report.get("lanes") or []:
            if lane.get("checks"):
                continue
            ran_on = lane.get("ran_on") or lane.get("node")
            if not ran_on:
                continue
            for cell in lane.get("cells") or []:
                metric = cell.get("metric")
                if metric not in HEADLINE:
                    continue
                cand = ((cell.get("arms") or {}).get("candidate") or {}).get("median")
                if not _finite_number(cand) or cand <= 0:
                    continue
                key = (lane["id"], ran_on, cell["model"], cell["server"], cell["point"], metric)
                value = Decimal(str(cand))
                prior = previous_value.get(key)
                if prior:
                    series_changes.setdefault(key, []).append((value - prior) / prior)
                previous_value[key] = value

    previous_regressions = set()
    if prior_reports:
        for lane in prior_reports[0].get("lanes") or []:
            if lane.get("checks"):
                continue
            for cell in lane.get("cells") or []:
                if cell.get("state") in ("regressed", "unconfirmed") and cell.get("owner") == "skippy":
                    previous_regressions.add(
                        (lane["id"], cell["model"], cell["server"], cell["point"], cell["metric"])
                    )
    return series_changes, previous_regressions


def lanes():
    """The checked lanes: each is one model on a pinned node, a disjoint host pool, or an
    unpinned hardware-guarded backend target. No node appears in more than one lane's pool."""
    value = read_json(NIGHTLY)
    if (type(value) is not dict or set(value) != {"schema_version", "rounds", "lanes"}
            or value["schema_version"] != 1 or type(value["lanes"]) is not list or not value["lanes"]):
        raise ValueError("invalid nightly performance lanes")
    rounds = count(value["rounds"], "rounds")
    if rounds > MAX_ROUNDS:
        raise ValueError(f"at most {MAX_ROUNDS} rounds fit the job's time budget")
    ids, pinned, result = set(), set(), []
    for lane in value["lanes"]:
        if type(lane) is not dict or not LANE_FIELDS <= set(lane) <= LANE_FIELDS | LANE_OPTIONAL:
            raise ValueError("a nightly lane names its id, backend, model, and node/nodes or hardware")
        name, backend, model = (lane[field] for field in ("id", "backend", "model"))
        if type(name) is not str or not LANE.fullmatch(name) or name in ids:
            raise ValueError(f"nightly lane ids are distinct lower-case words joined by dashes: {name!r}")
        if type(backend) is not str or backend not in BACKENDS:
            raise ValueError(f"{name}: unknown backend {backend!r}; the table holds {', '.join(sorted(BACKENDS))}")
        if type(model) is not str:
            raise ValueError(f"{name}: a lane measures one pinned model")
        raw_node, raw_nodes, hardware = lane.get("node"), lane.get("nodes"), lane.get("hardware")
        if hardware is not None:
            _validate_non_empty_text(hardware, f"{name}.hardware")
        if raw_node is not None and raw_nodes is not None:
            raise ValueError(f"{name}: specify either node or nodes, not both")
        if raw_nodes is not None:
            if (type(raw_nodes) is not list or not raw_nodes
                    or not all(type(item) is str and NODE.fullmatch(item) for item in raw_nodes)
                    or len(set(raw_nodes)) != len(raw_nodes)):
                raise ValueError(f"{name}: nodes must be a non-empty list of distinct valid JY node names")
            pool = list(raw_nodes)
        elif raw_node is not None:
            if type(raw_node) is not str or not NODE.fullmatch(raw_node):
                raise ValueError(f"{name}: a lane pins one JY node that no other lane uses")
            pool = [raw_node]
        else:
            if hardware is None:
                raise ValueError(f"{name}: an unpinned lane must declare hardware")
            if BACKENDS[backend]["pin_required"]:
                raise ValueError(f"{name}: backend {backend!r} requires a pinned node or node pool")
            pool = []
        for item in pool:
            if item in pinned:
                raise ValueError(f"{name}: a lane pins JY node(s) that no other lane uses ({item!r})")
        servers, trace = lane.get("servers"), lane.get("trace", False)
        if servers is not None:
            if type(servers) is not list or not all(type(server) is str for server in servers):
                raise ValueError(f"{name}: servers is a list of scenario server ids")
            scenario(servers)
        if type(trace) is not bool:
            raise ValueError(f"{name}: trace must be true or false")
        ids.add(name)
        pinned.update(pool)
        result.append({"id": name, "backend": backend, "node": pool[0] if len(pool) == 1 else None,
                       "nodes": pool, "hardware": hardware, "model": models([model])[0],
                       "servers": servers, "trace": trace, "rounds": rounds})
    return result


def matrix(lane_list):
    """The lanes as the strategy matrix of the workflow's measuring job, one call of the
    performance workflow each."""
    rows = []
    for lane in lane_list:
        pool = list(lane.get("nodes") or ([lane["node"]] if lane.get("node") else []))
        rows.append({
            **lane,
            "nodes": ",".join(pool),
            "node_pool": len(pool) > 1,
            "servers": ",".join(lane["servers"] or []),
        })
    return {"include": rows}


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


def _parity_pct(metric, arms):
    cand = (arms.get("candidate") or {}).get("median")
    ref = (arms.get("reference") or {}).get("median")
    if not (_finite_number(cand) and _finite_number(ref) and cand > 0 and ref > 0):
        return None
    ratio = 100.0 * cand / ref if HEADLINE[metric] == "higher" else 100.0 * ref / cand
    return ratio if math.isfinite(ratio) else None


def cells(record, mode, *, noise_config=None, series_changes=None, previous_regressions=None,
          lane_id=None, node=None, hardware=None, backend=None):
    """Every headline cell that tonight's commit and the baseline both measured, with its state.

    `regressed`: the candidate is worse by more than the cell's calibrated noise floor (or dynamic
    noise band) and none of its rounds reaches the baseline's. When `previous_regressions` is
    supplied and consecutive-night confirmation is enabled, first-night regressions become
    `unconfirmed` (`confirmed: False`). `improved` is the same the other way. `uncertain`: past the
    threshold with overlapping rounds, which counts as neither. `within`: inside the threshold. On a
    noise night both arms are one commit, so every cell is `noise`, whatever it measured.

    A regression is llama.cpp's when the pin moved and `llama-server` lost as much at that cell,
    to within the cell's effective tolerance; otherwise it is Skippy's. A cell an arm did not
    measure is left out: an unmeasured cell is never reported as a regression."""
    config = _resolved_noise_config(noise_config)
    host = record.get("host") or {}
    resolved_node = node if node is not None else host.get("node")
    resolved_hardware = hardware if hardware is not None else (host.get("gpu") or host.get("chip"))
    resolved_backend = backend if backend is not None else host.get("backend")
    result = []
    for row in summarize(record["samples"]):
        delta = row["candidate_vs_baseline"]
        if row["metric"] not in HEADLINE or delta is None:
            continue
        metric, arms = row["metric"], row["arms"]
        changes = None
        if series_changes is not None:
            if lane_id is not None and resolved_node is not None:
                changes = series_changes.get((lane_id, resolved_node, row["model"], row["server"], row["point"], metric))
            if changes is None and lane_id is not None:
                changes = series_changes.get((lane_id, row["model"], row["server"], row["point"], metric))
            if changes is None:
                changes = series_changes.get((row["model"], row["server"], row["point"], metric))
        cell_tolerance, noise_source = effective_tolerance(
            config, resolved_node, resolved_backend, row["model"], row["point"], metric, changes,
            hardware=resolved_hardware)
        moved = classify(metric, arms["candidate"]["median"], arms["baseline"]["median"],
                         tolerance=cell_tolerance)
        if mode == "noise":
            state = "noise"
        elif moved == "passed":
            state = "within"
        else:
            state = "uncertain" if delta["ranges_overlap"] else moved
        llama, owner, confirmed = row["reference_vs_baseline_reference"], None, False
        if state == "regressed":
            inherited = (llama is not None and not llama["ranges_overlap"]
                         and classify(metric, arms["reference"]["median"],
                                      arms["baseline-reference"]["median"],
                                      tolerance=cell_tolerance) == "regressed"
                         and worse(metric, delta["percent"]) - worse(metric, llama["percent"])
                         <= float(cell_tolerance) * 100)
            owner = "llama.cpp" if inherited else "skippy"
            if previous_regressions is not None and inference_noise_band.CONFIRM:
                confirmed = (lane_id, row["model"], row["server"], row["point"], metric) in previous_regressions
                if not confirmed:
                    state = "unconfirmed"
            else:
                confirmed = True
        result.append({"model": row["model"], "server": row["server"], "point": row["point"], "metric": metric,
                       "state": state, "owner": owner, "confirmed": confirmed,
                       "percent": delta["percent"], "parity_pct": _parity_pct(metric, arms),
                       "tolerance_pct": float(cell_tolerance * 100),
                       "noise_source": noise_source, "ranges_overlap": delta["ranges_overlap"],
                       "llama_percent": None if llama is None else llama["percent"],
                       "arms": arms, "rejected": row["rejected"],
                       "change": described(row, tolerance=cell_tolerance),
                       "llama_change": llama_change(row, tolerance=cell_tolerance)})
    return result


def _finite_number(value):
    return isinstance(value, (int, float)) and not isinstance(value, bool) and math.isfinite(value)


def _arm_pair_summary(by_arm):
    cand_vals, base_vals = by_arm.get("candidate"), by_arm.get("baseline")
    cand = float(statistics.median(cand_vals)) if cand_vals else None
    base = float(statistics.median(base_vals)) if base_vals else None
    delta = 100.0 * (cand - base) / base if cand is not None and base is not None and base > 0 else None
    if delta is not None and not math.isfinite(delta):
        delta = None
    return {"candidate": cand, "baseline": base, "delta_pct": delta}


def memory_observation(record):
    """Aggregate median compute_bytes and peak process memory per (model, server, point) across rounds.

    Diagnostic samples are excluded. Observation-only: never gates nightly pass/fail verdicts."""
    grouped = {}
    for sample in record.get("samples", []):
        if sample.get("diagnostic"):
            continue
        arm = sample.get("arm")
        if arm not in ("candidate", "baseline"):
            continue
        mem = sample.get("memory") or {}
        compute = mem.get("compute_bytes")
        proc = mem.get("process") or {}
        peak = proc.get("peak_footprint_bytes")
        if peak is None:
            peak = proc.get("peak_rss_bytes")
        key = (sample["model"], sample["server"], sample["point"])
        if _finite_number(compute) and compute >= 0:
            grouped.setdefault(key, {"compute": {}, "peak": {}})["compute"].setdefault(arm, []).append(compute)
        if _finite_number(peak) and peak >= 0:
            grouped.setdefault(key, {"compute": {}, "peak": {}})["peak"].setdefault(arm, []).append(peak)
    return [
        {
            "model": model,
            "server": server,
            "point": point,
            "compute_bytes": _arm_pair_summary(bucket["compute"]),
            "peak_process_bytes": _arm_pair_summary(bucket["peak"]),
        }
        for (model, server, point), bucket in sorted(grouped.items())
    ]


def resource_observation(record):
    """Aggregate median/max host CPU%, GPU%, and memory used/available per (model, server, point).

    Diagnostic samples are excluded. Observation-only: never gates nightly pass/fail verdicts."""
    grouped = {}
    for sample in record.get("samples", []):
        if sample.get("diagnostic"):
            continue
        res = sample.get("host_resources")
        if not isinstance(res, dict):
            continue
        key = (sample["model"], sample["server"], sample["point"])
        bucket = grouped.setdefault(key, {
            "samples": 0, "cpu_mean": [], "cpu_max": [], "gpu_mean": [], "gpu_max": [],
            "mem_used": [], "mem_avail": [], "gpu_mem_used": [], "foreign_gpu_pids": [],
        })
        seen = False
        for field, target in (
            ("cpu_util_pct_mean", "cpu_mean"),
            ("cpu_util_pct_max", "cpu_max"),
            ("gpu_util_pct_mean", "gpu_mean"),
            ("gpu_util_pct_max", "gpu_max"),
            ("memory_used_bytes_max", "mem_used"),
            ("memory_available_bytes_min", "mem_avail"),
            ("gpu_memory_used_bytes_max", "gpu_mem_used"),
        ):
            val = res.get(field)
            if _finite_number(val) and val >= 0:
                bucket[target].append(float(val))
                seen = True
        foreign = res.get("foreign_gpu_pids_max")
        if type(foreign) is int and foreign >= 0:
            bucket["foreign_gpu_pids"].append(foreign)
            seen = True
        if seen:
            bucket["samples"] += 1
    rows = []
    for (model, server, point), bucket in sorted(grouped.items()):
        if bucket["samples"] == 0:
            continue
        rows.append({
            "model": model,
            "server": server,
            "point": point,
            "samples": bucket["samples"],
            "cpu_util_pct_median": round(float(statistics.median(bucket["cpu_mean"])), 1) if bucket["cpu_mean"] else None,
            "cpu_util_pct_max": round(float(max(bucket["cpu_max"])), 1) if bucket["cpu_max"] else None,
            "gpu_util_pct_median": round(float(statistics.median(bucket["gpu_mean"])), 1) if bucket["gpu_mean"] else None,
            "gpu_util_pct_max": round(float(max(bucket["gpu_max"])), 1) if bucket["gpu_max"] else None,
            "memory_used_bytes_median": int(round(statistics.median(bucket["mem_used"]))) if bucket["mem_used"] else None,
            "memory_used_bytes_max": int(round(max(bucket["mem_used"]))) if bucket["mem_used"] else None,
            "memory_available_bytes_min": int(round(min(bucket["mem_avail"]))) if bucket["mem_avail"] else None,
            "gpu_memory_used_bytes_max": int(round(max(bucket["gpu_mem_used"]))) if bucket["gpu_mem_used"] else None,
            "foreign_gpu_pids_max": max(bucket["foreign_gpu_pids"]) if bucket["foreign_gpu_pids"] else None,
        })
    return rows


def receipt_audit_summary(record):
    """Aggregate optional C4 verifiable receipt outcomes across non-diagnostic samples and record."""
    counts = {"audit_pass": 0, "audit_fail": 0, "no_audit": 0, "no_answer": 0}
    overheads = []
    seen = False

    def ingest(entry):
        nonlocal seen
        if entry is None:
            return
        if isinstance(entry, str):
            mapped = RECEIPT_OUTCOMES.get(entry.strip().lower())
            if mapped is not None:
                counts[mapped] += 1
                seen = True
        elif isinstance(entry, list):
            for item in entry:
                ingest(item)
        elif isinstance(entry, dict):
            seen = True
            for raw_key, target in (("audit_pass", "audit_pass"), ("pass", "audit_pass"),
                                    ("audit_fail", "audit_fail"), ("fail", "audit_fail"),
                                    ("no_audit", "no_audit"), ("no_answer", "no_answer"),
                                    ("unanswered", "no_answer")):
                value = entry.get(raw_key)
                if type(value) is int and value >= 0:
                    counts[target] += value
            if "outcome" in entry:
                ingest(entry["outcome"])
            if "outcomes" in entry:
                ingest(entry["outcomes"])
            overhead = entry.get("overhead_pct")
            if _finite_number(overhead):
                overheads.append(float(overhead))

    ingest(record.get("receipt_audit"))
    for sample in record.get("samples", []):
        if sample.get("diagnostic"):
            continue
        if "receipt_audit" in sample:
            ingest(sample["receipt_audit"])
    if not seen:
        return None
    return {**counts, "overhead_pct": float(statistics.median(overheads)) if overheads else None}


def lane_report(lane, directory, candidate, baseline, mode, *, noise_config=None,
                series_changes=None, previous_regressions=None):
    """One lane's job: what its evidence checks found, and how tonight's commit compares in
    each cell. A lane without a finished job has a check that says so and no cells."""
    allowed_nodes = lane.get("nodes") or ([lane["node"]] if lane.get("node") else None)
    expected_hardware = lane.get("hardware")
    report = {**{field: lane[field] for field in ("id", "backend", "node", "model")},
              "ran_on": None, "job": None, "host": None, "cells": [],
              "memory_observation": [], "resource_observation": [], "receipt_audit": None}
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
    checks = audit(plan, record, allowed_nodes, hardware=expected_hardware)
    if (commits.get("candidate"), commits.get("baseline"), plan["models"]) != (candidate, baseline, [lane["model"]]):
        checks.insert(0, "its plan is not tonight's commits and this lane's model")
    host = record.get("host") or {}
    ran_on = host.get("node") or lane.get("node")
    resolved_hardware = host.get("gpu") or host.get("chip") or expected_hardware
    return {**report, "ran_on": ran_on, "host": resolved_hardware, "checks": checks,
            "cells": cells(record, mode, noise_config=noise_config, series_changes=series_changes,
                           previous_regressions=previous_regressions, lane_id=lane["id"],
                           node=ran_on, hardware=resolved_hardware, backend=lane["backend"]),
            "memory_observation": memory_observation(record),
            "resource_observation": resource_observation(record),
            "receipt_audit": receipt_audit_summary(record)}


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


def _threshold_cell(found):
    return f'±{found["tolerance_pct"]:.2f}% ({plain(found["noise_source"])})'


def _mib(value):
    return f"{value / (1024 ** 2):.1f} MiB" if value is not None else "—"


def _gib(value):
    return f"{value / (1024 ** 3):.1f} GiB" if value is not None else "—"


def _pct_pair(med, peak):
    if med is None and peak is None:
        return "—"
    left = f"{med:.1f}%" if med is not None else "—"
    right = f"{peak:.1f}%" if peak is not None else "—"
    return f"{left} / {right}"


def _gib_pair(med, peak):
    if med is None and peak is None:
        return "—"
    return f"{_gib(med)} / {_gib(peak)}"


def _delta_pct(value):
    return f"{value:+.1f}%" if value is not None else "—"


def _parity_cell(values):
    if not values:
        return "—"
    med = statistics.median(values)
    if len(values) == 1:
        return f"{med:.1f}%"
    return f"{med:.1f}% ({min(values):.1f}–{max(values):.1f}%, n={len(values)})"


def _parity_section(report):
    rows = []
    for lane in report["lanes"]:
        by_metric = {metric: [] for metric in HEADLINE}
        for found in lane.get("cells") or []:
            metric = found.get("metric")
            parity = found.get("parity_pct")
            if metric in by_metric and _finite_number(parity):
                by_metric[metric].append(float(parity))
        if any(by_metric.values()):
            rows.append([
                plain(lane["id"]),
                plain(lane.get("ran_on") or lane.get("node") or "any"),
                plain(lane["model"]),
                *(_parity_cell(by_metric[metric]) for metric in HEADLINE),
            ])
    if not rows:
        return []
    return [
        "## Skippy vs llama.cpp parity", "",
        "Machine-invariant ratio against `llama-server` (`>= 100%` means Skippy is at least as fast).", "",
        *table(["Lane", "Node", "Model", *(TITLES[metric][0] for metric in HEADLINE)], rows), "",
    ]


def _observation_sections(report):
    lines = []
    mem_rows = [
        [plain(lane["id"]), plain(entry["model"]), plain(entry["server"]), plain(entry["point"]),
         _mib(entry["compute_bytes"]["baseline"]), _mib(entry["compute_bytes"]["candidate"]),
         _delta_pct(entry["compute_bytes"]["delta_pct"]),
         _mib(entry["peak_process_bytes"]["baseline"]), _mib(entry["peak_process_bytes"]["candidate"]),
         _delta_pct(entry["peak_process_bytes"]["delta_pct"])]
        for lane in report["lanes"] for entry in lane.get("memory_observation") or []
    ]
    if mem_rows:
        lines += [
            "", "## Memory footprint (Observation only — non-gating)", "",
            "Median `compute_bytes` and peak process memory (`ri_phys_footprint` on macOS, `VmHWM` on Linux).", "",
            *table(["Lane", "Model", "Server", "Point", "Compute (Previous)", "Compute (Tonight)",
                    "Compute delta", "Peak memory (Previous)", "Peak memory (Tonight)", "Peak delta"], mem_rows),
        ]
    receipt_rows = [
        [plain(lane["id"]), plain(lane.get("ran_on") or lane["node"] or "unknown"), plain(lane["model"]),
         str(audit_summary["audit_pass"]), str(audit_summary["audit_fail"]),
         str(audit_summary["no_audit"]), str(audit_summary["no_answer"]),
         f'{audit_summary["overhead_pct"]:.2f}%' if audit_summary["overhead_pct"] is not None else "—"]
        for lane in report["lanes"] if (audit_summary := lane.get("receipt_audit")) is not None
    ]
    if receipt_rows:
        lines += [
            "", "## C4 verifiable receipts (Observation only — non-gating)", "",
            "Outcome distribution and serving overhead for `skippy audit-receipt`.", "",
            *table(["Lane", "Node", "Model", "AUDIT PASS", "AUDIT FAIL", "NO AUDIT", "NO ANSWER", "Overhead"],
                   receipt_rows),
        ]
    resource_rows = [
        [plain(lane["id"]), plain(lane.get("ran_on") or lane["node"] or "unknown"),
         plain(entry["model"]), plain(entry["point"]),
         _pct_pair(entry.get("cpu_util_pct_median"), entry.get("cpu_util_pct_max")),
         _pct_pair(entry.get("gpu_util_pct_median"), entry.get("gpu_util_pct_max")),
         _gib_pair(entry.get("memory_used_bytes_median"), entry.get("memory_used_bytes_max")),
         _gib(entry.get("memory_available_bytes_min")),
         str(entry["foreign_gpu_pids_max"]) if entry.get("foreign_gpu_pids_max") is not None else "—"]
        for lane in report["lanes"] for entry in lane.get("resource_observation") or []
    ]
    if resource_rows:
        lines += [
            "", "## Host resource utilisation (Observation only — non-gating)", "",
            "Median / peak host CPU, GPU, and memory utilisation sampled during measured rounds.", "",
            *table(["Lane", "Node", "Model", "Point", "CPU util (med / max)", "GPU util (med / max)",
                    "Host mem used (med / max)", "Host mem avail (min)", "Foreign GPU PIDs (max)"],
                   resource_rows),
        ]
    return lines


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
                  f'{totals["improvements"]} improvements, and {totals["uncertain"]} past the threshold with '
                  f'overlapping rounds, across {totals["cells"]} cells on {totals["lanes"]} lanes.', "",
                  f"A cell is regressed or improved when its medians differ by more than its calibrated noise floor "
                  f"(global floor {float(TOLERANCE):.0%}) and no round of one arm reaches the other's. A regression is "
                  "llama.cpp's when the pin moved and `llama-server` lost as much at that cell.", ""]
    regressions = changed(report, "regressed", ["Threshold", "Change", "llama.cpp change", "Whose"],
                          [_threshold_cell, lambda found: found["change"], lambda found: found["llama_change"],
                           lambda found: "llama.cpp" if found["owner"] == "llama.cpp" else "Skippy"])
    if regressions:
        lines += ["## Regressions", "", "Median (min–max, n) over the rounds.", "", *regressions, ""]
    unconfirmed = changed(report, "unconfirmed", ["Threshold", "Change", "llama.cpp change", "Whose"],
                          [_threshold_cell, lambda found: found["change"], lambda found: found["llama_change"],
                           lambda found: "llama.cpp" if found["owner"] == "llama.cpp" else "Skippy"])
    if unconfirmed:
        lines += ["## Unconfirmed regressions", "",
                  "First-night exceedances awaiting consecutive-night confirmation (non-gating).", "", *unconfirmed, ""]
    improvements = changed(report, "improved", ["Threshold", "Change"],
                           [_threshold_cell, lambda found: found["change"]])
    if improvements:
        lines += ["## Improvements", "", *improvements, ""]
    if report["mode"] == "noise":
        spread = changed(report, "noise", ["Threshold", "Difference"],
                         [_threshold_cell, lambda found: f'{found["percent"]:+.2f}%'])
        lines += ["## Spread of two equal builds", "", *(spread or ["No cell was measured by both arms."]), ""]
    lines += _parity_section(report)
    lines += ["## Evidence", "", "A lane's cells are like for like only when its checks held.", "",
              *table(["Lane", "Node", "Model", "Job", "Checks"],
                     [[plain(lane["id"]), plain(lane.get("ran_on") or lane["node"] or "any"),
                       plain(lane["model"]), plain(lane["job"] or "none"),
                       plain("; ".join(lane["checks"])) if lane["checks"] else "held"]
                      for lane in report["lanes"]])]
    lines += _observation_sections(report)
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
