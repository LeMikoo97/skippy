"""Collect the publishable metrics from source-bound Spark receipts."""

import hashlib
import json
from math import isfinite
from pathlib import Path
from statistics import fmean
import time

from .ci_artifacts import digest, write_json
from .inference_comparability import benchmark_functions
from .inference_inputs import fixture, input_hashes
from .inference_admission import split_admissions_digest
from .inference_metal import DEVICE as METAL_DEVICE
from .inference_throughput import collect, successful_run
from .inference_probe import WORKLOAD

WORKLOADS = {"pr": WORKLOAD, "nightly": "DGX Spark AgentX nightly v1",
             "release": "DGX Spark AgentX release v1"}
METAL_WORKLOADS = {"pr": "Apple M3 Ultra warm probe v2", "nightly": "Apple M3 Ultra AgentX nightly v1",
                   "release": "Apple M3 Ultra AgentX release v1"}
SMOKE_METRICS = ("prefill_tok_s", "decode_tok_s")
AGENTX_METRICS = ("output_tok_s", "ttft_p95_ms", "itl_p95_ms", "requests", "request_error_pct")
METRIC_NAMES = {"pr": SMOKE_METRICS, "nightly": AGENTX_METRICS, "release": AGENTX_METRICS}
# What the manifest says about a model beside its pinned files. A plan reads these and admission checks them
# against the files, so a benchmark measures nothing different: pinning one must not start every series again.
MODEL_FACTS = ("trained_context", "gguf_context_length")


def metric_value(value, *, positive=False):
    if type(value) not in (float, int) or not isfinite(value) or value < 0 or (positive and not value):
        raise ValueError("invalid inference measurement")
    return value


def await_artifacts(read):
    for attempt in range(13):
        try:
            return read()
        except RuntimeError as error:
            if "JY HTTP 404:" not in str(error) or attempt == 12:
                raise
            time.sleep(5)


def smoke_metrics(receipt):
    def rate(phase):
        tokens = metric_value(receipt[f"{phase}_tokens"], positive=True)
        millis = metric_value(receipt[f"{phase}_ms"], positive=True)
        return metric_value(tokens * 1000 / millis, positive=True)

    return {name: rate(phase) for name, phase in zip(SMOKE_METRICS, ("prefill", "decode"))}


def agentx_metrics(trials):
    if len(trials) != 2:
        raise ValueError("nightly AgentX requires exactly two trials")
    requests = []
    series = {key: [] for key in AGENTX_METRICS[:3]}
    for trial in trials:
        if (trial["aiperf_version"] != "0.14.0" or trial["is_complete"] is not True
                or trial["metadata"]["submission_valid"] is not True or trial["error_summary"] != []
                or metric_value(trial["request_error_rate"]["avg"]) != 0):
            raise ValueError("invalid or unsuccessful AgentX trial")
        count = metric_value(trial["request_count"]["avg"], positive=True)
        if int(count) != count:
            raise ValueError("AgentX request count is not an integer")
        requests.append(int(count))
        series["output_tok_s"].append(metric_value(trial["output_token_throughput"]["avg"], positive=True))
        series["ttft_p95_ms"].append(metric_value(trial["time_to_first_token"]["p95"], positive=True))
        series["itl_p95_ms"].append(metric_value(trial["inter_token_latency"]["p95"], positive=True))
    return {**{key: fmean(values) for key, values in series.items()},
            "requests": sum(requests), "request_error_pct": 0}


def benchmark_definition(profile, mode, backend="cuda"):
    functions = {
        "scripts/inference-execute.py": ["execute"],
        "scripts/lib/inference_checks.py": ["score"],
    }
    if mode == "split":
        functions["scripts/inference-execute.py"].append("prepare_split")
    files = ("ci/inference-quality.json",)
    if profile == "pr":
        functions["scripts/lib/inference_checks.py"].extend(["streaming", "request"])
        functions["scripts/lib/inference_nightly_metrics.py"] = ["smoke_metrics"]
        functions["scripts/lib/inference_throughput.py"] = ["collect", "totals"]
        files += ("scripts/lib/inference_probe.py",)
    else:
        functions["scripts/lib/inference_checks.py"].append("performance")
        functions["scripts/lib/inference_nightly_metrics.py"] = ["agentx_metrics"]
        files += ("ci/inference-corpus.json", "ci/aiperf-requirements.lock")
    if backend == "metal":
        functions["scripts/lib/inference_metal.py"] = ["device_and_budget", "available_memory", "offload"]
        functions["scripts/lib/ci_smoke.py"] = ["require_device"]
    return functions, files


def contract(profile, row, key):
    functions, files = benchmark_definition(profile, row["mode"], row.get("backend", "cuda"))
    model = {field: value for field, value in fixture(key).items() if field not in MODEL_FACTS}
    inputs = {
        "recipe_version": 2,
        "profile": profile, "mode": row["mode"], "device": METAL_DEVICE if row.get("backend") == "metal" else "NVIDIA GB10",
        "admission": "native-stage-plan-v2", "model": model,
        "harness": {name: digest(Path(name)) for name in files},
        "benchmark_functions": {path: benchmark_functions(path, names)
                                for path, names in functions.items()},
    }
    encoded = json.dumps(inputs, sort_keys=True, separators=(",", ":")).encode("utf-8")
    return hashlib.sha256(encoded).hexdigest()


def collect_measurements(pilot, job, row, sha, output, key, profile):
    if profile not in METRIC_NAMES:
        raise ValueError("unsupported inference evidence profile")
    run_id = successful_run(job, sha)
    prefix = f"/v1/artifacts/{run_id}"
    if profile == "pr":
        qualification, receipt = await_artifacts(lambda: collect(pilot, job, row, sha, output, key))
        measurements = smoke_metrics(receipt)
    else:
        qualification = await_artifacts(lambda: pilot.api("GET", prefix + "/raw/qualification.json"))
        trials = [
            await_artifacts(lambda: pilot.api("GET", f"{prefix}/profile/agentx-profile-{index}.json"))
            for index in range(2)
        ]
        measurements = agentx_metrics(trials)
    expected = {"source_sha": sha, "model": key, "mode": row["mode"], "profile": profile,
                "status": "passed", "artifact_manifest_sha256": input_hashes()["model_manifest_sha256"]}
    if any(qualification.get(field) != value for field, value in expected.items()):
        raise ValueError("nightly measurement provenance mismatch")
    backend = row.get("backend", "cuda")
    device = METAL_DEVICE if backend == "metal" else "NVIDIA GB10"
    if qualification.get("gpu", "").strip() != device or qualification.get("backend", "cuda") != backend:
        raise ValueError(f"inference evidence requires {backend} on {device}")
    admission_hash = None
    if row["mode"] == "split":
        admissions = await_artifacts(lambda: pilot.api("GET", prefix + "/raw/split-admissions.json"))
        admission_hash = split_admissions_digest(admissions)
        if qualification.get("split_admissions_sha256") != admission_hash:
            raise ValueError("nightly split admission evidence mismatch")
        write_json(output / "split-admissions.json", admissions)
    write_json(output / "measurements.json", {
        "schema_version": 1, "source_sha": sha, "configuration": row["id"], "profile": profile,
        "job_id": job["id"], "run_id": run_id, "split_admissions_sha256": admission_hash, "backend": backend,
        "contract_sha256": contract(profile, row, key), "metrics": measurements,
    })
