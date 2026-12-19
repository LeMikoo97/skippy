"""Adapt nightly controlled performance evidence to the public Hugging Face qualification schema."""

import hashlib
import json
from pathlib import Path

from .ci_artifacts import read_json
from .inference_nightly_metrics import metric_value
from .performance_nightly import evidence as lane_evidence
from .performance_plan import model_context, scenario
from .performance_report import HEADLINE

PROFILE = "nightly-performance"


def _actual_node(lane, record=None):
    host_node = ((record or {}).get("host") or {}).get("node")
    return host_node or lane.get("ran_on") or lane.get("node") or "unknown"


def contract_sha256(lane, record, server, point, applied, context, *, node=None):
    """Stable workload fingerprint for one controlled nightly cell."""
    model_info = (record.get("models") or {}).get(lane["model"]) or {}
    actual_node = node if node is not None else _actual_node(lane, record)
    payload = {
        "schema_version": 1,
        "backend": lane["backend"],
        "node": actual_node,
        "model": lane["model"],
        "model_revision": model_info.get("revision"),
        "trained_context": model_info.get("trained_context"),
        "context_per_lane": context,
        "server": {
            "id": server["id"],
            "lanes": server["lanes"],
            "pool_tokens": server["pool_tokens"],
            "skippy_flags": server.get("skippy_flags", {}),
        },
        "point": point,
        "applied": applied,
    }
    encoded = json.dumps(payload, sort_keys=True, separators=(",", ":")).encode("utf-8")
    return hashlib.sha256(encoded).hexdigest()


def _candidate_applied(record, model, server_id, point_id):
    applied = {
        json.dumps(sample.get("applied", {}), sort_keys=True)
        for sample in record.get("samples", [])
        if (sample.get("arm") == "candidate" and sample.get("model") == model
            and sample.get("server") == server_id and sample.get("point") == point_id)
    }
    if len(applied) != 1:
        return {}
    return json.loads(next(iter(applied)))


def _lane_record(directory):
    if directory is None or not (directory / "plan.json").is_file():
        return None, None
    plan = read_json(directory / "plan.json")
    jobs = plan.get("jobs") or []
    if not jobs:
        return plan, None
    measured = directory / f'{jobs[0]["label"]}-performance.json'
    if not measured.is_file():
        return plan, None
    return plan, read_json(measured)


def _failed_configuration(lane):
    workload = f'Controlled {lane["backend"]} · {_actual_node(lane)}'
    return {
        "id": lane["id"],
        "workload": workload,
        "outcome": "failed",
        "metrics": [{"workload": workload, "metric": metric, "measured": None} for metric in HEADLINE],
    }


def _lane_configurations(lane, directory):
    if lane.get("checks") or not lane.get("cells"):
        return [_failed_configuration(lane)]
    plan, record = _lane_record(directory)
    if plan is None or record is None:
        return [_failed_configuration(lane)]
    shape = scenario(plan.get("servers"))
    servers = {entry["id"]: entry for entry in shape["servers"]}
    grouped = {}
    for cell in lane["cells"]:
        if cell.get("metric") not in HEADLINE:
            continue
        candidate = (cell.get("arms") or {}).get("candidate")
        if not candidate or candidate.get("median") is None:
            continue
        key = (cell["model"], cell["server"], cell["point"])
        grouped.setdefault(key, []).append(cell)
    if not grouped:
        return [_failed_configuration(lane)]
    configurations = []
    for (model, server_id, point_id), items in sorted(grouped.items()):
        server = servers.get(server_id)
        point = next((entry for entry in (server or {}).get("points", []) if entry["id"] == point_id), None)
        if server is None or point is None:
            return [_failed_configuration(lane)]
        trained = ((record.get("models") or {}).get(model) or {}).get("trained_context")
        context = model_context(shape, server, trained) if trained is not None else server.get("context_per_lane", shape["context_per_lane"])
        applied = _candidate_applied(record, model, server_id, point_id)
        actual_node = _actual_node(lane, record)
        fingerprint = contract_sha256(lane, record, server, point, applied, context, node=actual_node)
        workload = f'Controlled {lane["backend"]} · {actual_node} · {server_id}'
        metrics = [
            {
                "workload": workload,
                "metric": cell["metric"],
                "contract_sha256": fingerprint,
                "measured": metric_value(cell["arms"]["candidate"]["median"], positive=True),
            }
            for cell in sorted(items, key=lambda entry: list(HEADLINE).index(entry["metric"]))
        ]
        configurations.append({
            "id": f'{lane["id"]}/{model}/{server_id}/{point_id}',
            "workload": workload,
            "outcome": "passed",
            "metrics": metrics,
        })
    return configurations


def nightly_performance_run(root: Path, source, run_id, attempt, started_at, report_passed):
    """Build a public qualification run record from nightly controlled performance evidence."""
    report_path = root / "nightly" / "nightly.json"
    report = read_json(report_path)
    if report.get("schema_version") != 1 or report.get("mode") not in {"commits", "noise"}:
        raise ValueError("invalid nightly performance report for publication")
    if report.get("candidate") != source:
        raise ValueError("nightly performance report candidate differs from workflow SHA")
    lanes = report.get("lanes") or []
    if not lanes:
        raise ValueError("nightly performance report has no lanes")
    directories = lane_evidence(root, lanes, str(run_id))
    configurations = []
    for lane in lanes:
        configurations.extend(_lane_configurations(lane, directories.get(lane["id"])))
    totals = report.get("totals") or {}
    passed = (
        report_passed
        and totals.get("unverified", 1) == 0
        and totals.get("regressions", 1) == 0
        and all(config["outcome"] == "passed" for config in configurations)
    )
    baseline = report.get("baseline", "")[:12]
    mode = report["mode"]
    note = (
        f"Controlled nightly performance ({mode}, same-host baseline {baseline}). "
        "Values are candidate medians over interleaved rounds; latency uses round p50. "
        "Nightly gating uses calibrated per-node/hardware/backend noise floors and dynamic "
        "same-host noise bands with consecutive-night confirmation; public card comparisons "
        "use the profile's noise band."
    )
    return {
        "id": f"{run_id}-{attempt}",
        "profile": PROFILE,
        "source_sha": source,
        "started_at": started_at,
        "outcome": "passed" if passed else "failed",
        "published": True,
        "configurations": configurations,
        "note": note,
    }
