"""Build inference reports from validated Actions artifacts."""

from pathlib import Path
import re
import sys

from .ci_artifacts import read_json
from .inference_admission import split_admissions_digest
from .inference_baselines import NIGHTLY_TOLERANCE
from .inference_noise_band import describe
from .inference_ladder import matrix
from .inference_nightly_metrics import METAL_WORKLOADS, METRIC_NAMES, WORKLOADS, contract, metric_value
from .inference_throughput import successful_run


def workload_for(entry):
    return (METAL_WORKLOADS if entry["backend"] == "metal" else WORKLOADS)[entry["profile"]]


def measurements(directory, entry, sha):
    receipt = read_json(directory / "measurements.json")
    job = read_json(directory / f'{entry["configuration"]}-job.json')
    run_id = successful_run(job, sha)
    expected = {
        "source_sha": sha, "configuration": entry["configuration"], "profile": entry["profile"],
        "job_id": job["id"], "run_id": run_id,
    }
    if (type(receipt.get("schema_version")) is not int or receipt["schema_version"] != 1
            or any(receipt.get(field) != value for field, value in expected.items())
            or receipt.get("backend", "cuda") != entry["backend"]
            or not re.fullmatch(r"job_[A-Za-z0-9_]+", job["id"])):
        raise ValueError("inference measurement receipt identity mismatch")
    if entry["mode"] == "split":
        formation = read_json(directory / f'{entry["configuration"]}-formation.json')
        members = formation["members"]
        if (formation["id"] != job["formation_id"] or formation["status"] != "succeeded"
                or len(members) != 2 or {member["role"] for member in members} != {"leader", "worker"}
                or any(member["status"] != "succeeded" for member in members)
                or not any(member["role"] == "leader" and member["job_id"] == job["id"] for member in members)):
            raise ValueError("nightly receipt requires a successful split formation")
        if receipt.get("split_admissions_sha256") != split_admissions_digest(read_json(directory / "split-admissions.json")):
            raise ValueError("nightly split admission evidence mismatch")
    workload = workload_for(entry)
    model = entry["configuration"].removeprefix("metal-").removesuffix(f'-{entry["mode"]}')
    fingerprint = contract(entry["profile"], entry, model)
    if receipt["contract_sha256"] != fingerprint:
        raise ValueError("inference workload fingerprint mismatch")
    values = receipt["metrics"]
    expected_metrics = METRIC_NAMES[entry["profile"]]
    if set(values) != set(expected_metrics):
        raise ValueError("incomplete inference metric roster")
    if ("request_error_pct" in values and metric_value(values["request_error_pct"]) != 0):
        raise ValueError("AgentX request errors invalidate the performance measurements")
    return workload, [
        {"workload": workload, "metric": key, "contract_sha256": fingerprint,
         "measured": metric_value(values[key], positive=key != "request_error_pct")}
        for key in expected_metrics
    ]


def failure_outcome(directory, entry, sha):
    path = directory / f'{entry["configuration"]}-job.json'
    if path.is_file():
        try:
            job = read_json(path)
            if job.get("repo_rev") == sha:
                return {"failed": "failed", "cancelled": "cancelled",
                        "expired": "failed"}.get(job.get("status"), "incomplete")
        except (OSError, ValueError, TypeError, AttributeError):
            pass
    return "incomplete"


def read_configuration(root, entry, sha, run_id, attempt, *, reuse_prior=True):
    prefix = f'inference-{entry["id"]}-{run_id}-'
    directory = root / f"{prefix}{attempt}"
    if reuse_prior and not directory.is_dir():
        prior = [int(suffix) for path in root.glob(f"{prefix}*")
                 if path.is_dir() and re.fullmatch(r"[1-9][0-9]*", suffix := path.name[len(prefix):])
                 and int(suffix) < int(attempt)]
        if prior:
            directory = root / f"{prefix}{max(prior)}"
    try:
        workload, rows = measurements(directory, entry, sha)
        return {"id": entry["configuration"], "workload": workload, "outcome": "passed", "metrics": rows}
    except (OSError, ValueError, KeyError, TypeError, AttributeError) as error:
        print(f'{entry["id"]}: unverified inference measurements ({type(error).__name__})', file=sys.stderr)
        workload = workload_for(entry)
        return {
            "id": entry["configuration"], "workload": workload,
            "outcome": failure_outcome(directory, entry, sha),
            "metrics": [{"workload": workload, "metric": metric, "measured": None}
                        for metric in METRIC_NAMES[entry["profile"]]],
        }


def qualification_run(root: Path, profile, source, run_id, attempt, started_at, matrix_passed, *, published=False):
    if profile not in METRIC_NAMES or (published and profile != "nightly"):
        raise ValueError("unsupported inference measurement profile")
    entries = (matrix(profile, source, include_smoke=published)
               + matrix(profile, source, include_smoke=published, backend="metal"))
    configs = [
        read_configuration(root, entry, source, run_id, attempt)
        for entry in entries
    ]
    passed = matrix_passed and all(config["outcome"] == "passed" for config in configs)
    return {
        "id": f"{run_id}-{attempt}", "profile": profile, "source_sha": source,
        "started_at": started_at, "outcome": "passed" if passed else "failed",
        "published": published, "configurations": configs,
        "note": (
            "AgentX values are means of two trial summaries. Request counts are combined. "
            + describe(NIGHTLY_TOLERANCE)
        ),
    }


def nightly_run(root: Path, source, run_id, attempt, started_at, matrix_passed):
    return qualification_run(root, "nightly", source, run_id, attempt, started_at, matrix_passed, published=True)
