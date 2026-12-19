"""Evaluate nightly measurements against saved, workload-compatible baselines."""

from copy import deepcopy
from decimal import Decimal
import re

from .inference_nightly_metrics import metric_value
from . import inference_noise_band as noise

TOLERANCE = Decimal("0.05")
DIRECTION = {
    "ttft_ms_p50": -1, "itl_ms_p50": -1,
    "prefill_tok_s": 1, "decode_tok_s": 1, "output_tok_s": 1,
    "ttft_p95_ms": -1, "itl_p95_ms": -1,
}
SHA = re.compile(r"[0-9a-f]{40}")
CONTRACT = re.compile(r"[0-9a-f]{64}")


def metric_key(configuration, item):
    return configuration, item["workload"], item["metric"]


def baseline_index(baselines):
    result = {}
    for item in baselines:
        key = metric_key(item["configuration"], item)
        if (item["metric"] not in DIRECTION or key in result
                or not SHA.fullmatch(item["source_sha"])
                or not CONTRACT.fullmatch(item["contract_sha256"])):
            raise ValueError("invalid or duplicate saved inference baseline")
        metric_value(item["value"], positive=True)
        result[key] = item
    return result


FLAT = object()


def classify(metric, measured, saved, band=FLAT, *, tolerance=TOLERANCE):
    """Judge a change against the band; a None band means too little history.

    Without a band the change is judged against the flat tolerance alone.
    """
    current, baseline = Decimal(str(measured)), Decimal(str(saved))
    signed = DIRECTION[metric] * (current - baseline)
    if abs(signed) <= baseline * tolerance:
        return "passed"
    if band is FLAT:
        return "improved" if signed > 0 else "regressed"
    if band is None:
        return "inconclusive"
    if abs(signed) <= baseline * Decimal(str(band)):
        return "noise"
    return "improved" if signed > 0 else "regressed"


def apply_baselines(run, baselines, history=None):
    """Compare with saved baselines; newest-first history enables noise bands."""
    result = deepcopy(run)
    active = baseline_index(deepcopy(baselines))
    changes = previous = None
    if history is not None:
        history = noise.earlier_runs(history, result["id"], profile=result.get("profile"))
        changes = noise.nightly_changes(history, DIRECTION)
        previous = noise.latest_measurements(history, DIRECTION)
    regression = False
    for config in result["configurations"]:
        if config["outcome"] != "passed":
            continue
        for row in config["metrics"]:
            metric = row["metric"]
            if metric not in DIRECTION:
                continue
            current = metric_value(row["measured"], positive=True)
            contract = row["contract_sha256"]
            if not CONTRACT.fullmatch(contract):
                raise ValueError("invalid inference workload fingerprint")
            key = metric_key(config["id"], row)
            saved = active.get(key)
            host = row.get("host") or config.get("host")
            host = host.strip() if isinstance(host, str) and host.strip() else None
            latest = {"value": current, "source_sha": result["source_sha"], "run_id": result["id"]}
            if host is not None:
                latest["host"] = host
            baseline_value = current
            if saved is None or saved["contract_sha256"] != contract:
                row["baseline_update"] = "seeded"
            else:
                row["reference"] = {"value": saved["value"], "source_sha": saved["source_sha"]}
                saved_host = saved.get("host")
                if host is not None and isinstance(saved_host, str) and saved_host.strip() and host != saved_host:
                    cross = f"cross-host: {host} vs {saved_host}"
                    row["note"] = f'{row["note"]} · {cross}' if row.get("note") else cross
                band = TOLERANCE
                if changes is not None:
                    row["noise_band"] = noise.noise_band(changes.get(key, []), TOLERANCE)
                    band = row["noise_band"]["band"]
                verdict = classify(metric, current, saved["value"], band)
                if verdict == "regressed" and previous is not None and noise.CONFIRM:
                    prior_contract, prior, _ = previous.get(key, (None, None, None))
                    if (prior_contract != contract or prior is None
                            or classify(metric, prior, saved["value"], band) != "regressed"):
                        verdict = "unconfirmed"
                elif (verdict == "improved" and previous is not None and noise.CONFIRM
                        and saved["source_sha"] != result["source_sha"]):
                    prior_contract, prior, prior_sha = previous.get(key, (None, None, None))
                    if (prior_contract != contract or prior is None
                            or prior_sha == saved["source_sha"]
                            or classify(metric, prior, saved["value"], band) != "improved"):
                        row["verdict"] = "unconfirmed_improvement"
                        continue
                    baseline_value = min(prior, current) if DIRECTION[metric] == 1 else max(prior, current)
                    row["promoted_value"] = baseline_value
                row["verdict"] = verdict
                if verdict == "regressed":
                    regression = True
                    continue
                if verdict in ("inconclusive", "unconfirmed"):
                    continue
                if verdict in ("passed", "noise") or saved["source_sha"] == result["source_sha"]:
                    saved["latest_passing"] = latest
                    continue
                row["baseline_update"] = "promoted"
            entry = {
                "configuration": config["id"], "workload": row["workload"], "metric": metric,
                "contract_sha256": contract, "value": baseline_value,
                "source_sha": result["source_sha"], "run_id": result["id"],
                "latest_passing": latest,
            }
            if host is not None:
                entry["host"] = host
            active[key] = entry
    if regression:
        result["outcome"] = "failed"
    return result, [active[key] for key in sorted(active)]
