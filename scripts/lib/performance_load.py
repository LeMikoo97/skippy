"""Drive one load point with the pinned AIPerf and read back what it measured."""

import json
import re
import shutil
import subprocess
import tempfile
from collections import Counter
from pathlib import Path

from .ci_artifacts import read_json
from .ci_process import command
from .inference_checks import verify_corpus
from .inference_inputs import downloaded_path, safe_relative

ROOT = Path(__file__).resolve().parents[2]
AIPERF_IN = ROOT / "ci/aiperf-requirements.in"


def _pinned_aiperf_version():
    for line in AIPERF_IN.read_text(encoding="utf-8").splitlines():
        match = re.fullmatch(r"aiperf==([0-9]+(?:\.[0-9]+)*)", line.strip())
        if match:
            return match.group(1)
    raise ValueError(f"missing pinned aiperf==<version> in {AIPERF_IN}")


AIPERF_VERSION = _pinned_aiperf_version()
AIPERF = ["uv", "tool", "run", "--python", "3.12", "--constraints", "ci/aiperf-requirements.lock",
          "--from", f"aiperf=={AIPERF_VERSION}", "aiperf", "profile"]
# A conversation point replays recorded conversations, each turn sent with the turns before it,
# instead of generated prompts. `bound` is what ends it: AgentX paces its turns from the traces'
# own gaps, so it runs for a time; ShareGPT sends each turn once the last is answered, so it runs
# for a number of requests.
# `smallest_tokens` is the corpus's shortest conversation at its pinned revision, input and output
# together: AIPerf replays only those that fit the context, so a model serving less has none to
# replay. AgentX's shortest carries a coding agent's system prompt; ShareGPT's turns all fit.
DATASETS = {
    "agentx": {"corpus": "ci/inference-corpus.json", "bound": "duration_s", "smallest_tokens": 44048},
    "sharegpt": {"corpus": "ci/inference-chat-corpus.json", "bound": "requests", "smallest_tokens": None},
}
# AgentX's scenario holds a shorter run to be no submission; a comparison is not one.
AGENTX_MINIMUM_S = 900
# Output name -> (AIPerf export metric, statistic). Missing metrics stay null; the raw
# export is retained beside them, so a renamed field is visible rather than zero.
METRICS = {
    "output_tok_s": ("output_token_throughput", "avg"),
    "request_per_s": ("request_throughput", "avg"),
    "ttft_ms_p50": ("time_to_first_token", "p50"),
    "ttft_ms_p95": ("time_to_first_token", "p95"),
    "itl_ms_p50": ("inter_token_latency", "p50"),
    "latency_ms_p50": ("request_latency", "p50"),
    "output_tokens_mean": ("output_sequence_length", "avg"),
}


def tokenizer(fixture):
    files = fixture["tokenizer_files"]
    path = downloaded_path(command([
        "hf", "download", fixture["tokenizer_repo"], "--revision", fixture["tokenizer_revision"],
        "--quiet", *files,
    ], timeout=600, capture_stdout=True))
    if any((path / safe_relative(name)).stat().st_size == 0 for name in files):
        raise ValueError("empty pinned tokenizer asset")
    return path


def request_rate(point, backend):
    """A rate point's arrivals per second on `backend`, or None for a point that keeps its
    concurrency in flight. A rate is set per backend, as each runs a different share of what
    its hardware can serve."""
    rates = point.get("request_rate")
    if rates is None:
        return None
    if backend not in rates:
        raise ValueError(f'{point["id"]} has no request rate for the {backend} backend')
    return rates[backend]


def dataset(point):
    """The dataset a conversation point replays, or None for a point of generated prompts."""
    return DATASETS[point["dataset"]] if "dataset" in point else None


def common_args(endpoint, point, coordinate, tokenizer_path, directory):
    return [
        *AIPERF, "--ui", "simple", "--url", endpoint, "--endpoint-type", "chat", "--streaming",
        # Nothing here reads AIPerf's server metrics or GPU telemetry, and under load their
        # optional collectors miss heartbeats, which marks the whole run incomplete.
        "--no-server-metrics", "--no-gpu-telemetry",
        "--model", coordinate, "--tokenizer", str(tokenizer_path), "--random-seed", "42",
        "--use-server-token-count", "--concurrency", str(point["concurrency"]),
        "--artifact-dir", str(directory),
    ]


def conversation_args(endpoint, point, coordinate, tokenizer_path, warmup, directory, context, corpus):
    args = [*common_args(endpoint, point, coordinate, tokenizer_path, directory),
            "--public-dataset", corpus["alias"]]
    if point["dataset"] == "agentx":
        # The scenario the nightly runs: it sets the trace pacing and ignore_eos itself, and
        # keeps only the traces whose turns fit a lane.
        args += ["--scenario", "inferencex-agentx-mvp", "--max-context-length", str(context)]
        cache_bust = point.get("cache_bust", "first-turn-prefix")
        if cache_bust != "none":
            args += ["--cache-bust", cache_bust]
        args += ["--benchmark-duration", str(point["duration_s"])]
        return args + (["--unsafe-override"] if point["duration_s"] < AGENTX_MINIMUM_S else [])
    # Each turn asks for its recorded reply's length and gets all of it, so every arm
    # generates the same tokens whatever its model would have stopped at. Aiperf only
    # accepts a warmup count above zero; leaving the flag out is how a point asks for none,
    # so a restart point measures a cold server from its first sent request.
    args = args + ["--request-count", str(point["requests"]), "--extra-inputs", "ignore_eos:true"]
    return args + (["--warmup-request-count", str(warmup)] if warmup else [])


def profile_args(endpoint, point, coordinate, tokenizer_path, warmup, directory, rate=None):
    args = [
        *common_args(endpoint, point, coordinate, tokenizer_path, directory),
        "--request-count", str(point["requests"]),
        "--synthetic-input-tokens-mean", str(point["input_tokens"]),
        "--synthetic-input-tokens-stddev", "0", "--output-tokens-mean", str(point["output_tokens"]),
        "--output-tokens-stddev", "0", "--extra-inputs", "ignore_eos:true",
    ]
    # Warmup zero means none: aiperf rejects a zero count, and omits the phase when the
    # flag is absent, which is what a restart point needs to measure a cold server.
    if warmup:
        args += ["--warmup-request-count", str(warmup)]
    if rate is not None:
        # Requests arrive on their own schedule, seeded so every arm sees the same one, and the
        # concurrency is only a ceiling. Kept in flight instead, requests that finish together
        # are replaced together, and every later wave queues the way the first one did.
        args += ["--request-rate", str(rate), "--arrival-pattern", "poisson"]
    if point["depth"]:
        # Prefix pool defaults to one shared prefix per concurrent request; prefix_pool_size
        # lets a point fan multiple lanes onto fewer prefixes or oversubscribe exact-state caps.
        args += ["--prefix-prompt-length", str(point["depth"]),
                 "--prefix-prompt-pool-size", str(point.get("prefix_pool_size", point["concurrency"]))]
    return args


def number(value):
    return float(value) if type(value) in {int, float} else None


def measurements(export):
    count, errors = export["request_count"]["avg"], export["request_error_rate"]["avg"]
    if (type(count) not in {int, float} or not count > 0 or errors != 0
            or export.get("error_summary") != [] or export.get("is_complete") is not True):
        raise ValueError("AIPerf produced empty, incomplete or failed request evidence")
    return {name: number((export.get(metric) or {}).get(statistic))
            for name, (metric, statistic) in METRICS.items()}


# How llama-server's answer reads when the requests in flight need more KV than its pool holds: a 500
# naming the context or, mid-stream, an error event AIPerf records as a response without content.
POOL_FULL = ("Context size has been exceeded", "No responses with actual content were received")
# The line llama-server logs for each error it sends a client, before the stream or within it.
SENT = re.compile(r"send_error: task id = \d+, error: (.*)")


def sent_errors(log, offset):
    """The errors a server's log says it sent after its first `offset` bytes."""
    with log.open("rb") as stream:
        stream.seek(offset)
        return [found.group(1).strip() for found in SENT.finditer(stream.read().decode("utf-8", "replace"))]


def per_request_records(directory):
    """The single AIPerf per-request JSONL export under `directory`, split into profiling and warmup records."""
    exports = list(directory.rglob("profile_export.jsonl"))
    if len(exports) != 1:
        raise ValueError(f"expected 1 profile_export.jsonl in {directory}, found {len(exports)}")
    # One record a line. A server's own error text sits inside a record, so split on newlines alone.
    records = [json.loads(line) for line in exports[0].read_text(encoding="utf-8").split("\n") if line.strip()]
    measured, warmup = ([record for record in records
                         if (record.get("metadata") or {}).get("benchmark_phase") == phase]
                        for phase in ("profiling", "warmup"))
    failed = Counter(json.dumps(record["error"], sort_keys=True) for record in measured if record.get("error"))
    cut_short = sum(1 for record in measured if not record.get("error")
                    and "output_sequence_length" not in (record.get("metrics") or {}))
    return measured, warmup, failed, cut_short


def unserved(directory, requests):
    """The measured requests the server did not serve in full, from AIPerf's per-request export:
    its errors as JSON text with their counts and how many streams were cut short, then every
    warmup request's record.

    AIPerf records an error for a request the server answers with one. A stream that ends on
    an error event it counts as served and leaves without an output length: that request is
    cut short here. None when nothing failed, and None unless the export accounts for every
    measured request, so a load run that broke off is never taken for the server's answer.
    """
    try:
        measured, warmup, failed, cut_short = per_request_records(directory)
    except ValueError:
        return None
    if len(measured) != requests or not (failed or cut_short):
        return None
    return failed, cut_short, warmup


def verify_fixed_count_coverage(directory, point):
    """Require complete per-request export coverage with no failed or cut-short streams."""
    expected = point["requests"]
    try:
        measured, _, failed, cut_short = per_request_records(directory)
    except ValueError as error:
        raise ValueError(f'{point["id"]}: {error}') from error
    if len(measured) != expected:
        raise ValueError(
            f'{point["id"]}: per-request export recorded {len(measured)} of {expected} profiling requests')
    if failed:
        raise ValueError(
            f'{point["id"]}: {sum(failed.values())} of {expected} requests failed in per-request export')
    if cut_short:
        raise ValueError(f'{point["id"]}: the server cut {cut_short} of {expected} streams short')


def rejection(directory, requests, sent):
    """What the server failed among the measured requests, from AIPerf's per-request export,
    checked against `sent`, the errors the server logged sending while the point ran.

    AIPerf does not always keep the server's reason for a request failed or cut short, so the
    server must have logged a full pool once for each. Its log has no phases, so that holds
    only while every warmup request was served in full. None when `unserved` is None. Any other
    error, in the export or the server's log, is a fault, at this point as at every other: it
    raises.
    """
    found = unserved(directory, requests)
    if found is None:
        return None
    failed, cut_short, warmup = found
    unexplained = [error for error in failed if not any(text in error for text in POOL_FULL)]
    if unexplained:
        raise ValueError(f"{sum(failed[error] for error in unexplained)} of {requests} requests failed "
                         f"with errors that are not a full KV pool, such as {json.loads(unexplained[0])}")
    if any(record.get("error") or "output_sequence_length" not in (record.get("metrics") or {})
           for record in warmup):
        raise ValueError("a warmup request failed or was cut short as well, so the server's refusals "
                         "cannot be matched to the measured requests")
    other = sorted({text for text in sent if POOL_FULL[0] not in text})
    if other:
        raise ValueError(f"the server sent errors that are not a full KV pool, such as {other[0]!r}")
    ended = sum(failed.values()) + cut_short
    if len(sent) != ended:
        raise ValueError(f"{ended} of {requests} requests failed or were cut short, but the server "
                         f"logged {len(sent)} refusals for a full KV pool")
    return {"requests": requests, "failed": sum(failed.values()), "cut_short": cut_short,
            "errors": [{"error_details": json.loads(error), "count": count}
                       for error, count in sorted(failed.items())]}


def run_point(endpoint, point, coordinate, tokenizer_path, warmup, directory: Path, *, may_reject, server_log,
              context, rate=None):
    """One point's metrics, or null metrics and what the server rejected where it may reject.
    `server_log` is the server's log, whose lines from this point give its reasons for a rejection.
    `context` is a lane's, which every turn of a replayed AgentX trace must fit.

    AIPerf counts a stream cut short as served and measures the point from the requests that
    finished. Where the server may not reject, that would report a broken point as a fast one,
    so a cut-short stream fails the point instead.
    """
    failure, entry = None, dataset(point)
    if entry is None:
        args = profile_args(endpoint, point, coordinate, tokenizer_path, warmup, directory, rate)
    else:
        corpus = read_json(Path(entry["corpus"]))
        directory.parent.mkdir(parents=True, exist_ok=True)
        # The loader resolves the dataset's main branch; the pin holds only if main has not moved.
        verify_corpus(corpus, directory.parent, f'{point["id"]}-before')
        args = conversation_args(endpoint, point, coordinate, tokenizer_path, warmup, directory, context, corpus)
    # AIPerf stages its ZeroMQ event bus under TMPDIR, and the job's own TMPDIR
    # lives under the workspace, whose path can exceed the 103-byte unix-socket
    # limit (this Mac's "Application Support" tree) before AIPerf adds its own
    # nesting. Anchor a short, space-free TMPDIR at /tmp instead.
    short_tmp = Path(tempfile.mkdtemp(prefix="aiperf-tmp-", dir="/tmp"))
    offset = server_log.stat().st_size
    try:
        command(args, timeout=5400, overrides={"TMPDIR": str(short_tmp)})
    except subprocess.CalledProcessError as error:
        # AIPerf exits non-zero, with no summary export, when every measured request failed.
        failure = error
    finally:
        shutil.rmtree(short_tmp, ignore_errors=True)
    if entry is not None:
        verify_corpus(corpus, directory.parent, f'{point["id"]}-after')
    rejected = rejection(directory, point["requests"], sent_errors(server_log, offset)) if may_reject else None
    if rejected is not None:
        return dict.fromkeys(METRICS), rejected
    if failure is not None:
        raise failure
    # A point that runs for a time has no request count to hold AIPerf's export to, so its
    # streams go unchecked. Fixed-count points fail closed on missing, ambiguous, short or
    # cut-short per-request exports.
    if "requests" in point:
        verify_fixed_count_coverage(directory, point)
    # AIPerf writes the summary at the artifact root and each phase under
    # phases/, so a recursive search sees three exports; the summary is the file
    # this point's numbers come from.
    export = directory / "profile_export_aiperf.json"
    if not export.is_file():
        raise ValueError(f'{point["id"]}: no AIPerf export in {directory}')
    return measurements(read_json(export)), None
