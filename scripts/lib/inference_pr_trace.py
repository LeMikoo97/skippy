"""Run and validate the 20-request Mooncake micro-trace sanity check on PR smoke."""

import json
import math
import re
import shutil
import tarfile
import tempfile
from pathlib import Path

from .ci_artifacts import digest, read_json, write_json
from .ci_process import command
from .inference_inputs import downloaded_path, safe_relative

ROOT = Path(__file__).resolve().parents[2]
AIPERF_IN = ROOT / "ci/aiperf-requirements.in"
PR_TRACE_CONFIGURATION = "qwen35-4b-standalone"
PR_TRACE_WORKLOAD = "DGX Spark PR trace v1"
PR_TRACE_PATH = Path("ci/inference-pr-trace.jsonl")
PR_TRACE_CONCURRENCY = 4
PR_TRACE_REQUESTS = 20
PR_TRACE_WARMUP = 2
PR_TRACE_CONTEXT = 8192
# Reserve 16 chat-template tokens per message for each user/assistant pair.
PR_TRACE_TURN_OVERHEAD_TOKENS = 32
PR_TRACE_BLOCK_SIZE = 512
ENDPOINT = "http://127.0.0.1:9337"

METRICS = {
    "output_tok_s": ("output_token_throughput", "avg"),
    "ttft_ms_p50": ("time_to_first_token", "p50"),
    "itl_ms_p50": ("inter_token_latency", "p50"),
    "request_per_s": ("request_throughput", "avg"),
}
BASE_KEYS = {
    "schema_version", "workload", "source_sha", "configuration",
    "trace_sha256", "concurrency", "requests", *METRICS,
}


def _pinned_aiperf_version():
    for line in AIPERF_IN.read_text(encoding="utf-8").splitlines():
        match = re.fullmatch(r"aiperf==([0-9]+(?:\.[0-9]+)*)", line.strip())
        if match:
            return match.group(1)
    raise ValueError(f"missing pinned aiperf==<version> in {AIPERF_IN}")


def trace_digest():
    return digest(ROOT / PR_TRACE_PATH)


def _positive_finite(value, name):
    if type(value) not in (int, float) or not math.isfinite(value) or value <= 0:
        raise ValueError(f"PR trace metric {name} must be a positive finite number")
    return float(value)


def parse_pr_trace_exports(directory: Path):
    """Verify every profiling request completed cleanly and extract summary metrics."""
    jsonl_exports = list(directory.rglob("profile_export.jsonl"))
    if len(jsonl_exports) != 1:
        raise ValueError(f"expected 1 profile_export.jsonl in {directory}, found {len(jsonl_exports)}")
    records = [json.loads(line) for line in jsonl_exports[0].read_text(encoding="utf-8").split("\n") if line.strip()]
    measured = [r for r in records if (r.get("metadata") or {}).get("benchmark_phase") == "profiling"]
    if len(measured) != PR_TRACE_REQUESTS:
        raise ValueError(f"PR trace expected {PR_TRACE_REQUESTS} profiling requests, found {len(measured)}")
    for index, record in enumerate(measured):
        if record.get("error"):
            raise ValueError(f"PR trace request {index} recorded error: {record['error']}")
        if "output_sequence_length" not in (record.get("metrics") or {}):
            raise ValueError(f"PR trace request {index} stream was cut short (missing output_sequence_length)")

    summary_path = directory / "profile_export_aiperf.json"
    if not summary_path.is_file():
        raise ValueError(f"missing AIPerf summary export in {directory}")
    export = read_json(summary_path)
    count = (export.get("request_count") or {}).get("avg")
    errors = (export.get("request_error_rate") or {}).get("avg")
    if (type(count) not in (int, float) or int(count) != PR_TRACE_REQUESTS or count != PR_TRACE_REQUESTS
            or type(errors) not in (int, float) or errors != 0
            or export.get("error_summary") != [] or export.get("is_complete") is not True):
        raise ValueError("PR trace AIPerf export is empty, incomplete, or recorded errors")
    return {
        name: _positive_finite((export.get(metric) or {}).get(stat), name)
        for name, (metric, stat) in METRICS.items()
    }


def read_trace_rows():
    path = ROOT / PR_TRACE_PATH
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines()]


def _validate_trace_rows(rows):
    """Check the fully hashed PR workload before AIPerf synthesizes prompts."""
    if len(rows) != PR_TRACE_REQUESTS:
        raise ValueError(f"PR trace expected {PR_TRACE_REQUESTS} rows, found {len(rows)}")
    block_lengths = {}
    sessions = {}
    for number, row in enumerate(rows, 1):
        if not isinstance(row, dict) or not row:
            raise ValueError(f"PR trace row {number} must be a nonempty object")
        for key in ("input_length", "output_length"):
            if type(row.get(key)) is not int or row[key] <= 0:
                raise ValueError(f"PR trace row {number} needs a positive integer {key}")
        length = row["input_length"]
        turn_tokens = length + row["output_length"]
        if turn_tokens > PR_TRACE_CONTEXT:
            raise ValueError(f"PR trace row {number} exceeds the server context")

        # AIPerf appends each user delta and live response to the session history.
        session = row.get("session_id")
        if session is not None and not isinstance(session, str):
            raise ValueError(f"PR trace row {number} needs a string session_id")
        cumulative, turn = sessions.get(session, (0, 0))
        cumulative += turn_tokens
        turn += 1
        if session:
            sessions[session] = cumulative, turn
        required = cumulative + PR_TRACE_TURN_OVERHEAD_TOKENS * turn
        if required > PR_TRACE_CONTEXT:
            raise ValueError(
                f"PR trace row {number} {session or 'single request'} turn {turn} "
                f"requires {required} tokens, exceeding server context {PR_TRACE_CONTEXT}"
            )

        ids = row.get("hash_ids")
        offsets = range(0, length, PR_TRACE_BLOCK_SIZE)
        if not isinstance(ids, list) or len(ids) != len(offsets):
            raise ValueError(f"PR trace row {number} needs {len(offsets)} hash_ids")
        seen = set()
        for block_id, offset in zip(ids, offsets):
            if type(block_id) is not int or not 0 <= block_id < 2**64:
                raise ValueError(f"PR trace row {number} needs unsigned 64-bit hash_ids")
            size = min(PR_TRACE_BLOCK_SIZE, length - offset)
            previous = block_lengths.setdefault(block_id, size)
            if previous != size:
                raise ValueError(f"PR trace row {number} hash_id {block_id} has lengths {previous} and {size} tokens")
            if block_id in seen:
                raise ValueError(f"PR trace row {number} has duplicate hash_id {block_id}")
            seen.add(block_id)


def validate_pr_trace(evidence, sha, configuration, trace_sha256, *, with_job=False):
    """Fail closed on malformed or mismatched PR trace receipts."""
    _validate_trace_rows(read_trace_rows())
    if not isinstance(evidence, dict):
        raise ValueError("PR trace evidence must be an object")
    expected_keys = BASE_KEYS | ({"job_id", "run_id"} if with_job else set())
    if set(evidence) != expected_keys:
        raise ValueError("PR trace receipt has unexpected or missing keys")
    if evidence["schema_version"] != 1 or evidence["workload"] != PR_TRACE_WORKLOAD:
        raise ValueError("PR trace schema or workload mismatch")
    if (evidence["source_sha"] != sha or evidence["configuration"] != configuration
            or evidence["trace_sha256"] != trace_sha256):
        raise ValueError("PR trace provenance mismatch")
    if evidence["concurrency"] != PR_TRACE_CONCURRENCY or evidence["requests"] != PR_TRACE_REQUESTS:
        raise ValueError("PR trace concurrency or request count mismatch")
    for name in METRICS:
        _positive_finite(evidence[name], name)
    return evidence


def _retain_archive(directory: Path, output: Path):
    if directory.is_dir():
        with tarfile.open(output / "pr-trace-aiperf.tar.gz", "w:gz") as archive:
            archive.add(directory, arcname="pr-trace")


def run_pr_trace(coordinate, fixture_entry, output: Path, sha, configuration):
    """Execute the 20-request Mooncake micro-trace via pinned AIPerf and write pr-trace.json."""
    _validate_trace_rows(read_trace_rows())
    revision = fixture_entry["tokenizer_revision"]
    if not re.fullmatch(r"[0-9a-f]{40}", revision):
        raise ValueError("unpinned tokenizer revision")
    files = fixture_entry["tokenizer_files"]
    tokenizer = downloaded_path(command([
        "hf", "download", fixture_entry["tokenizer_repo"], "--revision", revision, "--quiet", *files,
    ], timeout=600, capture_stdout=True))
    if any((tokenizer / safe_relative(name)).stat().st_size == 0 for name in files):
        raise ValueError("empty pinned tokenizer asset")

    version = _pinned_aiperf_version()
    directory = output / "pr-trace"
    args = [
        "uv", "tool", "run", "--python", "3.12", "--constraints", "ci/aiperf-requirements.lock",
        "--from", f"aiperf=={version}", "aiperf", "profile",
        "--ui", "simple", "--url", ENDPOINT, "--endpoint-type", "chat", "--streaming",
        "--no-server-metrics", "--no-gpu-telemetry",
        "--model", coordinate, "--tokenizer", str(tokenizer), "--random-seed", "42",
        "--use-server-token-count", "--concurrency", str(PR_TRACE_CONCURRENCY),
        "--custom-dataset-type", "mooncake_trace", "--input-file", str(PR_TRACE_PATH),
        "--isl-block-size", str(PR_TRACE_BLOCK_SIZE),
        "--request-count", str(PR_TRACE_REQUESTS), "--warmup-request-count", str(PR_TRACE_WARMUP),
        "--extra-inputs", "ignore_eos:true", "--artifact-dir", str(directory),
    ]
    short_tmp = Path(tempfile.mkdtemp(prefix="aiperf-tmp-", dir="/tmp"))
    try:
        command(args, timeout=900, overrides={"TMPDIR": str(short_tmp)})
    finally:
        shutil.rmtree(short_tmp, ignore_errors=True)
        _retain_archive(directory, output)

    metrics = parse_pr_trace_exports(directory)
    receipt = {
        "schema_version": 1,
        "workload": PR_TRACE_WORKLOAD,
        "source_sha": sha,
        "configuration": configuration,
        "trace_sha256": trace_digest(),
        "concurrency": PR_TRACE_CONCURRENCY,
        "requests": PR_TRACE_REQUESTS,
        **metrics,
    }
    validate_pr_trace(receipt, sha, configuration, receipt["trace_sha256"])
    write_json(output / "pr-trace.json", receipt)
    return receipt
