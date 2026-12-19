"""Reduce per-round samples to per-arm medians and spreads, and render the comparison."""

from collections import Counter
from decimal import Decimal
import json
import re
import statistics

from .inference_baselines import classify as baseline_classify
from .inference_markdown import OUTCOMES, UNAVAILABLE, number, plain, sha, table, utc
from .inference_nightly_metrics import metric_value
from .performance_load import request_rate
from .performance_plan import model_context

# Controlled comparisons and nightly regression checks use a 1% tolerance, independent of
# qualification's baseline tolerance.
TOLERANCE = Decimal("0.01")
# Higher is better for rates; lower is better for latencies.
HEADLINE = {"output_tok_s": "higher", "ttft_ms_p50": "lower", "itl_ms_p50": "lower"}
TITLES = {
    "output_tok_s": ("Output throughput", "tok/s", 1),
    "ttft_ms_p50": ("Time to first token (p50)", "ms", 1),
    "itl_ms_p50": ("Time between tokens (p50)", "ms", 1),
}
COLORS = {None: "#536574", "passed": "#2457a5", "improved": "#14704e", "regressed": "#ad3535"}
HEALTH_LABELS = {None: "New series", "passed": "Within tolerance", "improved": "Improved", "regressed": "Regressed"}
ARM_TITLES = {"baseline": "Baseline", "candidate": "Candidate", "reference": "Reference",
              "baseline-reference": "Baseline reference"}


def classify(metric, measured, previous, tolerance=TOLERANCE):
    return baseline_classify(metric, measured, previous, tolerance=tolerance)


def summarize(samples):
    """Group by (model, server, point, metric), then by arm: median, min, max and n over rounds.

    `rejected` counts, by arm, the rounds in which the arm's server rejected the point, and
    `settings_match` says whether the candidate and baseline ran it with the same settings.
    """
    groups, rejected, settings = {}, {}, {}
    for sample in samples:
        key = sample["model"], sample["server"], sample["point"]
        settings.setdefault(key, {}).setdefault(sample["arm"], set()).add(json.dumps({
            "applied": sample.get("applied", {}), "unsupported": sorted(sample.get("unsupported", []))}, sort_keys=True))
        if sample.get("rejected") is not None:
            rounds = rejected.setdefault(key, {})
            rounds[sample["arm"]] = rounds.get(sample["arm"], 0) + 1
        for metric, value in sample["metrics"].items():
            if value is None:
                continue
            key = (sample["model"], sample["server"], sample["point"], metric)
            groups.setdefault(key, {}).setdefault(sample["arm"], []).append(metric_value(value, positive=True))
    rows = []
    for (model, server, point, metric), by_arm in sorted(groups.items()):
        arms = {arm: {"median": statistics.median(values), "min": min(values), "max": max(values),
                      "n": len(values)} for arm, values in sorted(by_arm.items())}
        by_settings = settings[(model, server, point)]
        candidate, baseline = (by_settings.get(arm, set()) for arm in ("candidate", "baseline"))
        matched = not candidate or not baseline or (len(candidate) == len(baseline) == 1 and candidate == baseline)
        rows.append({"settings_match": matched, "model": model, "server": server, "point": point, "metric": metric,
                     "arms": arms, "rejected": rejected.get((model, server, point), {}),
                     "candidate_vs_baseline": change(arms.get("candidate"), arms.get("baseline")) if matched else None,
                     "reference_vs_baseline_reference": change(arms.get("reference"),
                                                               arms.get("baseline-reference"))})
    return rows


def change(candidate, baseline):
    if not candidate or not baseline or not baseline["median"]:
        return None
    overlap = candidate["min"] <= baseline["max"] and baseline["min"] <= candidate["max"]
    return {"percent": 100 * (candidate["median"] - baseline["median"]) / baseline["median"],
            "ranges_overlap": overlap}


def cell(stats, rejected):
    """An arm's rounds at one point: what they measured, and how many of them its server rejected."""
    if not stats:
        return f"rejected (n={rejected})" if rejected else "—"
    measured = f'{stats["median"]:.1f} ({stats["min"]:.1f}–{stats["max"]:.1f}, n={stats["n"]})'
    return f"{measured}; rejected n={rejected}" if rejected else measured


def against_control(rows, shape, servers):
    """In a comparison of servers, each server's candidate against the first server named, at the point
    in the same place: the servers differ only in their flags, so a change between them is the flags'."""
    places = {server["id"]: [point["id"] for point in server["points"]] for server in shape["servers"]}
    control = servers[0]
    candidate = {(row["model"], row["server"], row["point"], row["metric"]): row["arms"].get("candidate")
                 for row in rows}
    for row in rows:
        twin = places[control][places[row["server"]].index(row["point"])]
        row["control"] = {"server": control,
                          "stats": candidate.get((row["model"], control, twin, row["metric"]))}
        row["candidate_vs_control"] = (None if row["server"] == control
                                       else change(row["arms"].get("candidate"), row["control"]["stats"]))
    return rows


def described(metric, delta, measured, previous, tolerance=TOLERANCE):
    result = classify(metric, measured["median"], previous["median"], tolerance=tolerance)
    overlap = "; round ranges overlap" if delta["ranges_overlap"] else "; round ranges do not overlap"
    return f'{delta["percent"]:+.2f}% · {HEALTH_LABELS[result]}{overlap}'


def verdict(row, tolerance=TOLERANCE):
    if not row.get("settings_match", True):
        return "Different settings — no matched-settings verdict"
    arms = row["arms"]
    if "control" in row:
        if row["server"] == row["control"]["server"]:
            return "Control"
        delta = row["candidate_vs_control"]
        return "New series" if delta is None else described(row["metric"], delta, arms["candidate"],
                                                            row["control"]["stats"], tolerance=tolerance)
    delta = row["candidate_vs_baseline"]
    return "New series" if delta is None else described(row["metric"], delta, arms["candidate"], arms["baseline"],
                                                        tolerance=tolerance)


def llama_change(row, tolerance=TOLERANCE):
    """llama.cpp at the candidate's pin against the baseline's: moving with Skippy means llama.cpp moved."""
    delta, arms = row["reference_vs_baseline_reference"], row["arms"]
    return "—" if delta is None else described(row["metric"], delta, arms["reference"], arms["baseline-reference"],
                                                tolerance=tolerance)


def report_view(host, rows, record):
    """Build the controlled comparison view consumed by the summary renderer."""
    candidate = next(arm for arm in record["arms"] if arm["label"] == "candidate")
    configurations, counts = {}, Counter()
    for row in rows:
        if (row["metric"] not in HEADLINE or "candidate" not in row["arms"]
                or not row.get("settings_match", True)):
            continue
        key = row["model"], row["server"], row["point"]
        workload = (f'Controlled {((record.get("host") or {}).get("backend") or "metal")} · {host}'
                    f' · {row["server"]} · {row["point"]}')
        configuration = configurations.setdefault(key, {
            "id": "/".join(key), "label": " · ".join(key), "group": host,
            "workload": workload, "outcome": "passed", "metrics": {},
        })
        arms = row["arms"]
        compared = [(title, arms[label]["median"]) for label, title in ARM_TITLES.items() if label in arms]
        reference = None
        if "baseline" in arms:
            reference = metric_value(arms["baseline"]["median"], positive=True)
        elif row.get("candidate_vs_control"):
            reference = metric_value(row["control"]["stats"]["median"], positive=True)
            # A chart draws these arms in place of its reference, so the server measured against is one.
            compared.insert(0, (f'{row["control"]["server"]} (control)', reference))
        measured = metric_value(arms["candidate"]["median"], positive=True)
        result = None if reference is None else classify(row["metric"], measured, reference)
        change_pct = None if reference is None else (measured / reference - 1) * 100
        configuration["metrics"][row["metric"]] = {
            "metric": row["metric"], "workload": workload, "measured": measured,
            "reference_value": reference, "change_pct": change_pct,
            "health_verdict": result, "comparison_arms": compared,
        }
        counts[result or "new"] += 1
    ordered = list(configurations.values())
    metrics = tuple(metric for metric in HEADLINE if any(metric in config["metrics"] for config in ordered))
    run = {"id": "controlled", "source_sha": candidate["sha"], "started_at": record["started_at"],
           "profile": "controlled performance", "outcome": "passed"}
    return {"run": run, "configurations": ordered, "metrics": metrics, "counts": dict(counts)}


def health_measurement(metric, value):
    if value is None:
        return UNAVAILABLE
    _, unit, scale = TITLES[metric]
    return f"{number(value) * scale:,.2f} {unit}"


def mermaid_quoted(value):
    return json.dumps(re.sub(r"[^a-zA-Z0-9 ./(),%:+_-]", " ", value))


def measured_panels(metric, configurations):
    _, unit, scale = TITLES[metric]
    lines = []
    for config in configurations:
        row = config["metrics"].get(metric)
        if row is None or row["measured"] is None:
            continue
        arms = row["comparison_arms"]
        if arms:
            labels = [label for label, _ in arms]
            values = [value * scale for _, value in arms]
        else:
            labels, values = ["This run"], [row["measured"] * scale]
            if row["reference_value"] is not None:
                labels.insert(0, "Saved reference")
                values.insert(0, row["reference_value"] * scale)
        delta = "" if row["change_pct"] is None else f'{row["change_pct"]:+.2f}% · '
        title = re.sub(r"[\n\r\x60|<>]", " ", config["label"])
        verdict_key = row["health_verdict"]
        lines.extend(["", "#### " + title, "",
                      f'**{row["measured"] * scale:,.2f} {unit} · {delta}{HEALTH_LABELS[verdict_key]}**', "",
                      "```mermaid", "---", "config:", "  themeVariables:", "    xyChart:",
                      f'      plotColorPalette: "{COLORS[verdict_key]}"', "---", "xychart-beta",
                      "    x-axis [" + ", ".join(mermaid_quoted(label) for label in labels) + "]",
                      "    y-axis " + mermaid_quoted(unit) + " 0 --> " + str(max(values) * 1.2 or 1),
                      "    bar [" + ", ".join(f"{value:.8f}" for value in values) + "]", "```"])
    return lines


def health_sections(view):
    run, counts = view["run"], view["counts"]
    tolerance = f"{TOLERANCE * 100:.0f}%"
    lines = [
        f'**{counts.get("regressed", 0)} regressions · {counts.get("improved", 0)} improvements · '
        f'{counts.get("passed", 0)} within tolerance · {counts.get("new", 0)} first measurements**', "",
        f'{utc(run["started_at"]):%d %b %Y %H:%M UTC} · Engine {sha(run["source_sha"])} · '
        f'{plain(run["profile"])} · Qualification: {OUTCOMES[run["outcome"]]} · **Tolerance: ±{tolerance}**', "",
        f'{len(view["configurations"])} measured configurations. Counts refer to performance metrics. '
        'First measurements establish new series and have no trend verdict.',
    ]
    if not view["configurations"]:
        lines.extend(["", "No performance measurements available."])
    regressions = []
    for config in view["configurations"]:
        for metric, row in config["metrics"].items():
            if row["health_verdict"] == "regressed":
                regressions.append((abs(row["change_pct"]), [
                    plain(config["label"]), TITLES[metric][0],
                    health_measurement(metric, row["measured"]),
                    health_measurement(metric, row["reference_value"]), f'{row["change_pct"]:+.2f}%',
                ]))
    if regressions:
        regressions.sort(key=lambda entry: entry[0], reverse=True)
        lines.extend(["", "## What regressed", "", *table(
            ["Configuration", "Metric", "Latest", "Reference", "Change"], [row for _, row in regressions],
        )])
    if view["metrics"]:
        lines.extend([
            "", "## Measured comparisons", "",
            "Each panel compares the measured value with its comparison reference. "
            "The comparison colour indicates its 1% verdict: green improved, blue within tolerance, "
            "red regressed, and grey a new series. No unmeasured samples are filled in.",
        ])
        for metric in view["metrics"]:
            lines.extend(["", "### " + TITLES[metric][0], *measured_panels(metric, view["configurations"])])
    if view["configurations"]:
        lines.extend(["", "## Latest numbers", "",
                      "Candidate medians and signed changes against the supplied baseline from the same experiment. "
                      "Higher throughput and lower latency are better.", ""])
        grouped = {}
        for config in view["configurations"]:
            grouped.setdefault(config["group"], []).append(config)
        for heading, configs in grouped.items():
            headers = ["Model"] + [f"{TITLES[metric][0]} ({TITLES[metric][1]})" for metric in view["metrics"]]
            table_rows = []
            for config in configs:
                cells = [plain(config["label"] + " · " + config["workload"])]
                for metric in view["metrics"]:
                    row = config["metrics"].get(metric)
                    if row is None:
                        cells.append(UNAVAILABLE)
                        continue
                    value = health_measurement(metric, row["measured"]).rsplit(" ", 1)[0]
                    annotation = HEALTH_LABELS[row["health_verdict"]]
                    if row["change_pct"] is not None:
                        annotation = f'{row["change_pct"]:+.2f}% · {annotation}'
                    cells.append(f"{value} ({annotation})")
                table_rows.append(cells)
            lines.extend(["### " + heading, "", *table(headers, table_rows), ""])
    lines.extend([
        "", "## Measurement notes", "",
        "Medians over measured rounds on the same host. Latency uses each round’s p50; "
        "round ranges and sample counts are listed below. Range overlap is an uncertainty "
        "note and does not replace the ±1% tolerance verdict. "
        "These arm comparisons are not a time history. Diagnostic trace passes are excluded.", "",
        f'The ±{tolerance} rule expresses tolerance, not statistical significance. '
        'Comparisons preserve workload identity; a changed benchmark starts a new series.',
    ])
    return lines


def _memory_section(record, shown):
    grouped = {}
    for sample in record.get("samples", []):
        if sample.get("diagnostic"):
            continue
        proc = (sample.get("memory") or {}).get("process") or {}
        peak = proc.get("peak_footprint_bytes")
        if peak is None:
            peak = proc.get("peak_rss_bytes")
        if peak is None:
            continue
        key = (sample["model"], sample["server"], sample["point"])
        grouped.setdefault(key, {}).setdefault(sample["arm"], []).append(peak)
    if not grouped:
        return []
    mem_rows = []
    for (model, server, point), by_arm in sorted(grouped.items()):
        medians = {arm: statistics.median(vals) for arm, vals in by_arm.items()}
        cells = [f"{medians[arm] / (1024 ** 2):.1f} MiB" if arm in medians else "—" for arm in shown]
        cand, base = medians.get("candidate"), medians.get("baseline")
        delta = f"{100 * (cand - base) / base:+.1f}%" if cand is not None and base else "—"
        mem_rows.append([plain(model), plain(server), plain(point), *cells, delta])
    return ["", "## Process memory (peak)", "",
            "Peak server process memory per point (physical footprint on macOS, RSS on Linux).", "",
            *table(["Model", "Server", "Point", *(ARM_TITLES[arm] for arm in shown), "Change"], mem_rows)]


def markdown(title, host, rows, record):
    view = report_view(host, rows, record)
    lines = ["# " + plain(title), "", "Host: " + plain(host), "",
             *health_sections(view), "",
             "## Round ranges", "", "Median (min–max, n). Reference is the optional llama.cpp arm. "
             "Its measurements are shown separately from the candidate/baseline verdict. "
             "Rejected is the number of rounds in which its server failed requests at a point "
             "that needs more KV than its pool holds.", ""]
    if any(not row.get("settings_match", True) for row in rows):
        lines.extend(["Candidate and baseline applied different settings in some cells. Both measurements are "
                      "retained below; those cells are excluded from matched-settings verdict counts.", ""])
    pinned = any("baseline-reference" in row["arms"] for row in rows)
    control = next((row["control"]["server"] for row in rows if "control" in row), None)
    if control is not None:
        lines += [f"Servers are compared with {plain(control)}, the first named: each differs from it only "
                  "in its Skippy flags, so Change is the flags' effect on the candidate.", ""]
    if pinned:
        lines += ["The candidate moves the llama.cpp pin, so Baseline reference is llama.cpp at the "
                  "baseline's pin, and llama.cpp change compares the two references: a change in both "
                  "columns is llama.cpp's, a change in Change alone is Skippy's.", ""]
    shown = [label for label in ARM_TITLES if pinned or label != "baseline-reference"]
    detail = []
    for row in rows:
        if row["metric"] in HEADLINE:
            arms = row["arms"]
            detail.append([plain(row[field]) for field in ("model", "server", "point", "metric")] +
                          [cell(arms.get(arm), row["rejected"].get(arm, 0)) for arm in shown] + [verdict(row)] +
                          ([llama_change(row)] if pinned else []))
    lines.extend(table(["Model", "Server", "Point", "Metric", *(ARM_TITLES[arm] for arm in shown), "Change",
                        *(["llama.cpp change"] if pinned else [])], detail))
    lines.extend(_memory_section(record, shown))
    return "\n".join(lines) + "\n"


def rows(record, shape, committed_at, job, pull_requests, branches=None):
    """One flat row per measured sample, for a table that graphs runs over time.

    The diagnostic pass is left out. Every row carries what it was measured on and with,
    so rows from many runs can share one table: `committed_at` orders arms by commit,
    `started_at` orders runs by when they ran. An arm that `pull_requests` maps to a pull
    request, or `branches` to a branch, has `on_main` false, so a graph of main's history can
    leave it out; llama.cpp's server has it null. What an arm applied or lacked differs by arm,
    so it is kept as JSON text and every row has the same columns. A point the server rejected
    keeps its row: its metrics are null and `rejected` holds what was rejected, as JSON text.
    """
    arms = {arm["label"]: arm for arm in record["arms"]}
    points = {(server["id"], point["id"]): (server, point)
              for server in shape["servers"] for point in server["points"]}
    host = record["host"]
    for sample in record["samples"]:
        arm = arms[sample["arm"]]
        pull_request = pull_requests.get(sample["arm"])
        branch = (branches or {}).get(sample["arm"])
        server, point = points[(sample["server"], sample["point"])]
        mem = sample.get("memory") or {}
        proc = mem.get("process") or {}
        kv_bytes = (
            sum(item.get("bytes", 0) for item in mem.get("kv_caches", []))
            + sum(item.get("bytes", 0) for item in mem.get("recurrent", []))
            if ("kv_caches" in mem or "recurrent" in mem) else None
        )
        yield {
            "schema_version": 3, "job": job, "started_at": record.get("started_at"),
            "harness": record["harness"], "scenario_sha256": record["scenario_sha256"],
            "backend": host.get("backend"), "gpu": host.get("gpu"), "chip": host.get("chip"),
            "macos": host.get("macos"), "os": host.get("os"), "os_version": host.get("os_version"),
            "kernel": host.get("kernel"), "driver_version": host.get("driver_version"),
            "toolkit_version": host.get("toolkit_version"), "node": host.get("node"),
            "split": bool(host.get("split", False)), "worker_node": host.get("worker_node"),
            "metal_working_set_bytes": host.get("metal_working_set_bytes"),
            "arm": sample["arm"], "kind": arm["kind"], "sha": arm["sha"],
            "committed_at": committed_at.get(arm["sha"]), "binary_sha256": arm["binary_sha256"],
            "on_main": None if arm["kind"] != "skippy" else pull_request is None and branch is None,
            "pull_request": pull_request, "branch": branch,
            "model": sample["model"], "model_revision": record["models"][sample["model"]]["revision"],
            "server": sample["server"], "lanes": server["lanes"], "pool_tokens": server["pool_tokens"],
            "context_per_lane": model_context(shape, server, record["models"][sample["model"]]["trained_context"]),
            "point": sample["point"], "concurrency": point["concurrency"], "dataset": point.get("dataset"),
            "depth": point.get("depth"), "prefix_pool_size": point.get("prefix_pool_size"),
            "cache_bust": point.get("cache_bust"), "restart_before": bool(point.get("restart_before", False)),
            "restart_stop_s": (sample.get("restart") or {}).get("stop_s"),
            "restart_ready_s": (sample.get("restart") or {}).get("ready_s"),
            "input_tokens": point.get("input_tokens"),
            "output_tokens": point.get("output_tokens"), "requests": point.get("requests"),
            "duration_s": point.get("duration_s"), "request_rate": request_rate(point, host.get("backend")),
            "round": sample["round"],
            "applied": json.dumps(sample["applied"], sort_keys=True),
            "unsupported": json.dumps(sample["unsupported"]),
            "rejected": None if sample["rejected"] is None else json.dumps(sample["rejected"], sort_keys=True),
            "memory_compute_bytes": mem.get("compute_bytes"),
            "memory_kv_bytes": kv_bytes,
            "memory_peak_rss_bytes": proc.get("peak_rss_bytes"),
            "memory_process_peak_rss_bytes": proc.get("process_peak_rss_bytes"),
            "memory_peak_footprint_bytes": proc.get("peak_footprint_bytes"),
            "memory_process_peak_footprint_bytes": proc.get("process_peak_footprint_bytes"),
            "memory_end_rss_anon_bytes": proc.get("end_rss_anon_bytes"),
            "memory_end_rss_file_bytes": proc.get("end_rss_file_bytes"),
            **sample["metrics"],
        }
