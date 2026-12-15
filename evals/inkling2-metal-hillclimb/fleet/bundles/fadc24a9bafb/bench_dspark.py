"""Archive-fixture decode benchmark for the IQ2_M + DSpark campaign.

Drives one llama-server with the Atomic reference workload: doubled archive text
truncated to 4000 tokens (SHA-256 checked), 64 greedy tokens, seed 42, ignore_eos,
no prompt cache. Every run prints one JSON line, the last line is the summary.

All inputs come from the environment so the same file serves the local shell and
the JY job.
"""
import hashlib
import json
import os
import statistics
import struct
import subprocess
import sys
import time
from urllib.request import Request, build_opener, ProxyHandler

HTTP = build_opener(ProxyHandler({}))

SERVER = os.environ["BENCH_SERVER"]
MODEL = os.environ["BENCH_MODEL"]
DRAFT = os.environ.get("BENCH_DRAFT", "")
PROMPT = os.environ["BENCH_PROMPT"]
PORT = int(os.environ.get("BENCH_PORT", "19400"))
TAG = os.environ.get("BENCH_TAG", "run")
CTX = int(os.environ.get("BENCH_CTX", "4096"))
NPRED = int(os.environ.get("BENCH_NPRED", "64"))
REPS = int(os.environ.get("BENCH_REPS", "5"))
DEPTH = os.environ.get("BENCH_DEPTH", "0")
EXTRA = os.environ.get("BENCH_EXTRA", "").split()
LOG = os.environ.get("BENCH_LOG", f"/tmp/{TAG}.server.log")

# first 4000 ids of the doubled archive text, little-endian int32
PROMPT_SHA256 = os.environ.get(
    "BENCH_PROMPT_SHA256",
    "a7515e85dd84a09fba80c6c2436c36be8bef0097eeb825e5e72ae52c475a81b0",
)

base = f"http://127.0.0.1:{PORT}"
cmd = [SERVER, "-m", MODEL, "--ctx-size", str(CTX), "-ngl", "999",
       "-fit", "off", "--host", "127.0.0.1", "--port", str(PORT), "--jinja",
       "--batch-size", "1024", "--ubatch-size", "1024", "--no-webui"]
if DEPTH != "0":
    cmd += ["-md", DRAFT, "-ngld", "999", "--spec-type", "draft-dspark",
            "--spec-draft-n-max", DEPTH, "--spec-draft-n-min", "0", "--spec-draft-p-min", "0"]
cmd += EXTRA

log = open(LOG, "w")
proc = subprocess.Popen(cmd, stdout=log, stderr=subprocess.STDOUT)


def dump_log(tag):
    """Print the server's own output, so a failed start is diagnosable from the job log."""
    try:
        with open(LOG, errors="replace") as f:
            lines = f.read().splitlines()
    except OSError as exc:
        print(f"SERVER_LOG unavailable: {exc}", flush=True)
        return
    print(f"--- {tag} server log tail ({len(lines)} lines) ---", flush=True)
    for line in lines[-40:]:
        print(line, flush=True)
    print("--- end server log ---", flush=True)


def wait_ready():
    for _ in range(1800):
        try:
            with HTTP.open(base + "/health", timeout=2) as r:
                r.read()
            return
        except Exception:
            pass
        if proc.poll() is not None:
            dump_log(TAG)
            raise SystemExit(f"server exited {proc.returncode}; see {LOG}")
        time.sleep(1)
    raise SystemExit("server did not become ready")


def run_once():
    text = open(PROMPT, encoding="utf-8").read() * 2
    with HTTP.open(Request(base + "/tokenize",
                           json.dumps(dict(content=text, add_special=False, parse_special=False)).encode(),
                           {"Content-Type": "application/json"}), timeout=900) as r:
        tokens = json.load(r)["tokens"][:int(os.environ.get("BENCH_LIMIT", "4000"))]
    sha = hashlib.sha256(struct.pack("<%di" % len(tokens), *tokens)).hexdigest()
    if PROMPT_SHA256 != "none" and len(tokens) == 4000 and sha != PROMPT_SHA256:
        raise SystemExit(f"prompt token hash mismatch {sha}")
    payload = dict(prompt=tokens, n_predict=NPRED, temperature=0, seed=42, ignore_eos=True,
                   cache_prompt=False, id_slot=0, stream=True, return_tokens=True)
    out, first, timings = [], None, {}
    start = time.perf_counter()
    with HTTP.open(Request(base + "/completion", json.dumps(payload).encode(),
                           {"Content-Type": "application/json"}), timeout=3600) as resp:
        for line in resp:
            if not line.startswith(b"data:"):
                continue
            d = line[5:].strip()
            if d == b"[DONE]":
                break
            ev = json.loads(d)
            if "error" in ev:
                raise RuntimeError(ev["error"])
            if ev.get("tokens"):
                if first is None:
                    first = time.perf_counter()
                out.extend(ev["tokens"])
            if ev.get("stop"):
                timings = ev.get("timings") or {}
                break
    return dict(ttft_s=(first - start) if first else None, n=len(out),
                tps=timings.get("predicted_per_second"),
                prompt_ms=timings.get("prompt_ms"),
                draft_n=timings.get("draft_n"),
                draft_n_accepted=timings.get("draft_n_accepted"),
                ids_sha=hashlib.sha256(struct.pack("<%di" % len(out), *out)).hexdigest()[:16],
                tokens=out)


def server_evidence():
    """Lines that prove the intended path ran, so a silent fallback is visible."""
    keys = ("DFlash target features via", "llama_process returned",
            "draft-dspark", "device buffer", "host copies", "n_max=")
    hits = []
    try:
        with open(LOG, errors="replace") as f:
            for line in f:
                if any(k in line for k in keys):
                    hits.append(line.rstrip())
    except OSError:
        pass
    return hits[-12:]


def engine_metrics():
    """The Atomic engine exposes budget and expert-read counters via /metrics."""
    import re
    try:
        with HTTP.open(base + "/metrics", timeout=10) as response:
            return {k: int(v) for k, v in re.findall(
                r"^llamacpp:engine_memory_(\w+)\s+(\d+)$", response.read().decode(), re.M)}
    except Exception:
        return {}


try:
    wait_ready()
    metrics_before = engine_metrics() if os.environ.get("BENCH_METRICS") == "1" else {}
    reps = []
    for _ in range(REPS):
        try:
            r = run_once()
        except Exception:
            dump_log(TAG)
            raise
        reps.append(r)
        print(json.dumps({k: r[k] for k in ("ttft_s", "n", "tps", "prompt_ms",
                                           "draft_n", "draft_n_accepted", "ids_sha")}), flush=True)
    metrics_after = engine_metrics() if os.environ.get("BENCH_METRICS") == "1" else {}
    tps = [r["tps"] for r in reps if r["tps"]]
    ttft = [r["ttft_s"] for r in reps if r["ttft_s"]]
    summary = dict(tag=TAG, depth=DEPTH, reps=len(reps),
                   median_tps=statistics.median(tps) if tps else None,
                   min_tps=min(tps) if tps else None, max_tps=max(tps) if tps else None,
                   median_ttft=statistics.median(ttft) if ttft else None,
                   draft_n=reps[0]["draft_n"], draft_n_accepted=reps[0]["draft_n_accepted"],
                   ids_sha=sorted({r["ids_sha"] for r in reps}),
                   tokens=reps[0]["tokens"], evidence=server_evidence())
    if metrics_before or metrics_after:
        summary["budget_high_water_bytes"] = metrics_after.get("budget_high_water_bytes")
        for key in ("expert_logical_read_bytes", "expert_cache_misses"):
            if key in metrics_before and key in metrics_after:
                summary[key] = metrics_after[key] - metrics_before[key]
    print("INKLING2_RESULT " + json.dumps(summary), flush=True)
finally:
    proc.terminate()
    try:
        proc.wait(timeout=30)
    except Exception:
        proc.kill()
