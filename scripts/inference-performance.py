#!/usr/bin/env python3
"""Compare Skippy commits, and llama.cpp's own server, on one host of any backend in the table."""

import argparse
import base64
import http.client
import json
import os
import re
import shutil
import subprocess
import sys
import traceback
import tarfile
import tempfile
import time
from contextlib import nullcontext
from datetime import datetime, timezone
from pathlib import Path
from urllib.parse import quote
from urllib.request import Request

from lib.ci_artifacts import digest, read_json, write_json
from lib.ci_process import cancel_on_signal, capture, command, start, stop
from lib.ci_smoke import curl
from lib.gguf_header import trained_context
from lib.inference_checks import ENDPOINT, memory_figures, offload
from lib.inference_inputs import admit as admit_model
from lib.inference_inputs import fixture
from lib.jy_qualification import ORIGIN, Pilot
from lib.performance_arms import (build, capabilities, may_reject, require_split_capabilities,
                                    server_args, server_flags, supports)
from lib.performance_backends import BACKENDS
from lib.performance_load import request_rate, run_point, tokenizer
from lib.performance_plan import (SCENARIO, arms, branch_name, comparison, formation_spec, job_spec,
                                  model_context, models, nodes, pull_request_head, pull_request_number,
                                  request_tokens, round_order, scenario, split_pairs)
from lib.performance_report import against_control, markdown, rows, summarize
from lib.performance_split import measure_split, split_peers, split_role
from lib.process_memory import MemoryMonitor

REPO = "Mesh-LLM/skippy"
LLAMA_REPO = "ggml-org/llama.cpp"
WORK = Path("target/inference-performance")
# One file per arm, as each arm builds in a job step of its own.
BUILT = WORK / "built"
# What the steps after `start` and `model` read back: each arm's options, each admitted model.
HELPS = WORK / "helps.json"
MODELS = WORK / "models"
RECORD = "performance.json"
# Outside the artifact directory: artifact names are flat, so the traces travel as one archive.
TRACES = WORK / "traces"
TERMINAL = {"succeeded", "failed", "cancelled", "expired"}
CONTROLLER_ERRORS = (OSError, ValueError, KeyError, RuntimeError, subprocess.SubprocessError,
                     http.client.HTTPException)


def github(path):
    return json.loads(command(["gh", "api", path], overrides={"GH_TOKEN": os.environ["GH_TOKEN"]},
                              capture_stdout=True))


def resolve_main(ref):
    """A commit already on protected main."""
    if not re.fullmatch(r"[A-Za-z0-9._/-]{1,200}", ref):
        raise ValueError(f"invalid ref: {ref!r}")
    sha = github(f"repos/{REPO}/commits/{quote(ref, safe='')}")["sha"]
    if github(f"repos/{REPO}/compare/{sha}...main")["status"] not in {"ahead", "identical"}:
        raise ValueError(f"{ref} ({sha[:12]}) is not on main")
    return sha


def resolve(ref):
    """A commit on main, with `pr:N` an open pull request's head, or with `branch:NAME` a branch's head, as
    (commit, N or None, NAME or None). Only collaborators with write access can push a branch here, which is
    the same bar `pr:N` sets for its author."""
    branch = branch_name(ref)
    if branch is not None:
        return github(f"repos/{REPO}/branches/{quote(branch, safe='')}")["commit"]["sha"], None, branch
    number = pull_request_number(ref)
    if number is None:
        return resolve_main(ref), None, None
    pull = github(f"repos/{REPO}/pulls/{number}")
    sha = pull_request_head(pull, REPO)
    login = pull["user"]["login"]
    permission = github(f"repos/{REPO}/collaborators/{quote(login, safe='')}/permission")["permission"]
    if permission not in {"admin", "maintain", "write"}:
        raise ValueError("native performance PR author must be a repository collaborator with write access")
    return sha, number, None


def off_main(pull_requests, branches=None):
    """A line for each arm taken from a pull request or a branch, so no report reads as main's."""
    return "".join([*(f"The {label} was selected from PR #{number}.\n\n"
                      for label, number in pull_requests.items() if number is not None),
                    *(f"The {label} was selected from branch {name}.\n\n"
                      for label, name in (branches or {}).items() if name is not None)])


def reference_pin(sha):
    content = github(f"repos/{REPO}/contents/llama_cpp/upstream.txt?ref={sha}")
    return base64.b64decode(content["content"]).decode("utf-8").strip()


def committed_at(arm_list):
    """When each arm's commit was made, so stored rows can be graphed in commit order."""
    return {arm["sha"]: github(f'repos/{REPO if arm["kind"] == "skippy" else LLAMA_REPO}/commits/'
                               f'{arm["sha"]}')["commit"]["committer"]["date"] for arm in arm_list}


def admit(evidence):
    harness = capture(["git", "rev-parse", "HEAD"]).strip()
    candidate, candidate_pull, candidate_branch = resolve(os.environ["CANDIDATE"])
    baseline, baseline_pull, baseline_branch = (resolve(os.environ["BASELINE"]) if os.environ.get("BASELINE")
                                                else (None, None, None))
    pull_requests = {"candidate": candidate_pull, "baseline": baseline_pull}
    branches = {"candidate": candidate_branch, "baseline": baseline_branch}
    with_reference = os.environ.get("REFERENCE", "true") == "true"
    trace = os.environ.get("TRACE", "false") == "true"
    split = os.environ.get("SPLIT", "false") == "true"
    backend = os.environ.get("BACKEND") or ("cuda" if split else "metal")
    if split and with_reference:
        raise ValueError("split formations support Skippy arms only; set REFERENCE=false")
    arm_list = (arms(candidate, baseline, reference_pin(candidate),
                     None if baseline is None else reference_pin(baseline)) if with_reference
                else arms(candidate, baseline, None))
    keys = models([key.strip() for key in os.environ["MODELS"].split(",") if key.strip()])
    raw_nodes = [node.strip() for node in os.environ.get("NODES", "").split(",") if node.strip()]
    rounds = int(os.environ.get("ROUNDS") or 3)
    servers = [server.strip() for server in os.environ.get("SERVERS", "").split(",") if server.strip()] or None
    if split:
        pairs = split_pairs(raw_nodes)
        jobs = [{"label": f"{leader}-{worker}", "kind": "formation", "leader": leader, "worker": worker,
                 "spec": formation_spec(harness, arm_list, keys, rounds, (leader, worker),
                                        f"{leader}-{worker}", trace=trace, backend=backend, servers=servers)}
                for leader, worker in pairs]
    else:
        pins = nodes(raw_nodes)
        jobs = [{"label": node or "any",
                 "spec": job_spec(harness, arm_list, keys, rounds, node, node or "any",
                                  trace=trace, backend=backend, servers=servers)}
                for node in (pins or [None])]
    evidence.mkdir(parents=True, exist_ok=True)
    write_json(evidence / "plan.json", {"harness": harness, "backend": backend, "split": split, "arms": arm_list,
                                        "models": keys,
                                        "rounds": rounds, "trace": trace, "servers": servers,
                                        "pull_requests": pull_requests,
                                        "branches": branches,
                                        "committed_at": committed_at(arm_list), "jobs": jobs})
    for arm in arm_list:
        print(f'{arm["label"]}: {arm["kind"]} {arm["sha"]}')
    print(off_main(pull_requests, branches), end="")
    kind_label = "formation(s)" if split else "job(s)"
    print(f"backend {backend}: {len(jobs)} {kind_label}, {len(keys)} model(s), {rounds} round(s); nothing has run yet")


def resource_id(identifier):
    if not isinstance(identifier, str) or not re.fullmatch(r"[a-zA-Z0-9_]+", identifier):
        raise ValueError("invalid JY resource id")
    return identifier


def _is_formation(entry_or_id):
    if isinstance(entry_or_id, dict):
        return entry_or_id.get("kind") == "formation" or str(entry_or_id.get("id") or "").startswith("frm_")
    return isinstance(entry_or_id, str) and entry_or_id.startswith("frm_")


def _resolve_formation(pilot, identifier, formation, evidence=None):
    if evidence is not None:
        write_json(evidence / f"{identifier}-formation.json", formation)
    members = formation.get("members") or []
    jobs_by_role = {}
    for member in members:
        job_id = member.get("job_id")
        if job_id:
            member_job = pilot.api("GET", f"/v1/jobs/{resource_id(job_id)}")
            if evidence is not None:
                write_json(evidence / f"{job_id}-job.json", member_job)
            jobs_by_role[member.get("role")] = member_job
    leader_job = jobs_by_role.get("leader")
    worker_job = jobs_by_role.get("worker")
    ok = (formation.get("status") == "succeeded"
          and leader_job is not None and leader_job.get("status") == "succeeded"
          and worker_job is not None and worker_job.get("status") == "succeeded")
    return {
        "id": identifier, "kind": "formation",
        "status": "succeeded" if ok else formation.get("status", "failed"),
        "formation": formation, "leader_job": leader_job, "worker_job": worker_job,
        "runs": (leader_job or {}).get("runs") or [],
    }


def cancel(pilot, ledger, observed=None, evidence=None):
    failures = []
    entries = read_json(ledger)
    for entry in entries:
        identifier = entry if isinstance(entry, str) else entry.get("id")
        is_formation = _is_formation(entry)
        route = "/v1/formations" if is_formation else "/v1/jobs"
        try:
            if identifier is None:
                # JY replays the existing job or formation for a project-scoped idempotency key.
                recovered = pilot.api("POST", route, {
                    "spec": entry["spec"], "idempotency_key": entry["idempotency_key"]})
                identifier = resource_id(recovered["id"])
                entry["id"] = identifier
                save_ledger(ledger, entries)
            resource = pilot.api("GET", f"{route}/{resource_id(identifier)}")
            if resource.get("status") in TERMINAL:
                if observed is not None:
                    observed[identifier] = (
                        _resolve_formation(pilot, identifier, resource, evidence)
                        if is_formation else resource
                    )
            else:
                pilot.api("POST", f"{route}/{identifier}/cancel")
        except CONTROLLER_ERRORS as error:
            failures.append(f"{identifier or entry.get('idempotency_key')}: {error}")
    if failures:
        raise RuntimeError("could not cancel: " + "; ".join(failures))


def wait(pilot, identifier, evidence, deadline, *, kind="job"):
    if kind == "formation" or identifier.startswith("frm_"):
        while time.monotonic() < deadline:
            formation = pilot.api("GET", f"/v1/formations/{identifier}")
            write_json(evidence / f"{identifier}-formation.json", formation)
            members = formation.get("members") or []
            if formation.get("status") in TERMINAL and (
                    not members or all(member.get("status") in TERMINAL for member in members)):
                return _resolve_formation(pilot, identifier, formation, evidence)
            time.sleep(30)
        raise RuntimeError(f"{identifier} did not finish before the controller deadline")
    while time.monotonic() < deadline:
        job = pilot.api("GET", f"/v1/jobs/{identifier}")
        write_json(evidence / f"{identifier}-job.json", job)
        if job["status"] in TERMINAL:
            return job
        time.sleep(30)
    raise RuntimeError(f"{identifier} did not finish before the controller deadline")


def keep_logs(pilot, run_id, label, evidence, exports=True):
    """Each server's log, the builds' logs and AIPerf's per-request exports, beside the measurements:
    what a surprising or failed point is read from, kept with the evidence rather than only in JY.
    Without `exports`, the caller has fetched AIPerf's exports itself."""
    listed = pilot.api("GET", f"/v1/artifacts/{run_id}")["artifacts"]
    names = {key.rsplit("/", 2)[2] for key in (artifact["key"] for artifact in listed)}
    logs = evidence / f"{label}-logs"
    for name in sorted(names):
        if name.endswith(".log") and name != "job.log":
            logs.mkdir(parents=True, exist_ok=True)
            download(pilot, run_id, name, logs / name)
    if exports and "aiperf.tar.gz" in names:
        download(pilot, run_id, "aiperf.tar.gz", evidence / f"{label}-aiperf.tar.gz")


def download(pilot, run_id, name, path):
    """An artifact that is not JSON, streamed to `path`."""
    # Artifacts are namespaced by kind: raw/, log/ and trace/ files are served
    # under their kind segment, and the raw route alone 404s the others.
    last = None
    for kind in ("raw", "log", "trace"):
        request = Request(f"{ORIGIN}/v1/artifacts/{run_id}/{kind}/{quote(name, safe='')}",
                          headers={"Authorization": "Bearer " + pilot.auth(),
                                   "User-Agent": "skippy-inference-ci/1.0"})
        temporary = None
        try:
            with tempfile.NamedTemporaryFile(dir=path.parent, prefix=path.name + ".", delete=False) as stream:
                temporary = Path(stream.name)
                with pilot.opener.open(request, timeout=900) as response:
                    headers = getattr(response, "headers", None)
                    expected = headers.get("Content-Length") if headers is not None else None
                    shutil.copyfileobj(response, stream)
                if expected is not None:
                    expected_bytes = int(expected.strip())
                    actual_bytes = stream.tell()
                    if actual_bytes != expected_bytes:
                        raise OSError(
                            f"{name}: truncated download ({actual_bytes} of {expected_bytes} bytes)")
            temporary.replace(path)
            return
        except (OSError, ValueError, http.client.HTTPException) as error:
            last = error
        finally:
            if temporary is not None:
                temporary.unlink(missing_ok=True)
    raise last


def collect(pilot, job, plan, label, evidence):
    run = (job.get("runs") or [{}])[-1]
    run_id = resource_id(run.get("id"))
    result = pilot.api("GET", f"/v1/artifacts/{run_id}/raw/performance.json")
    if result.get("harness") != plan["harness"] or [
        (arm["label"], arm["sha"]) for arm in result.get("arms", [])
    ] != [(arm["label"], arm["sha"]) for arm in plan["arms"]]:
        raise ValueError(f"{label}: performance evidence does not match the admitted plan")
    write_json(evidence / f"{label}-performance.json", result)
    (evidence / f"{label}-rows.jsonl").write_text(
        "".join(json.dumps(row, sort_keys=True) + "\n"
                for row in rows(result, scenario(plan.get("servers")), plan["committed_at"], job["id"],
                                plan["pull_requests"], plan.get("branches"))),
        encoding="utf-8")
    download(pilot, run_id, "aiperf.tar.gz", evidence / f"{label}-aiperf.tar.gz")
    trace_notice = ""
    if plan["trace"]:
        try:
            download(pilot, run_id, "traces.tar.gz", evidence / f"{label}-traces.tar.gz")
        except CONTROLLER_ERRORS as error:
            trace_notice = f"\nDiagnostic trace archive unavailable: {error}\n"
    for failure in result.get("diagnostic", {}).get("failures", []):
        trace_notice += f"\nDiagnostic trace failed: {failure}\n"
    keep_logs(pilot, run_id, label, evidence, exports=False)
    host = f'{result["host"].get("gpu") or result["host"].get("chip") or "unknown device"}' \
           f' ({result["host"].get("node") or "unknown node"})'
    summary = summarize(result["samples"])
    if comparison(plan["arms"], plan.get("servers")) == "servers":
        against_control(summary, scenario(plan["servers"]), plan["servers"])
    return markdown(f"Inference performance: {label}", host, summary, result) + trace_notice


def save_ledger(path, entries):
    pending = path.with_suffix(".pending")
    write_json(pending, entries)
    pending.replace(path)


def dispatch(evidence):
    pilot, plan = Pilot(), read_json(evidence / "plan.json")
    ledger, submissions, identifiers = evidence / "jobs.json", [], []
    save_ledger(ledger, submissions)
    run = f'{os.environ.get("GITHUB_RUN_ID", "local")}-{os.environ.get("GITHUB_RUN_ATTEMPT", "1")}'
    deadline = time.monotonic() + 20700
    finished_by_id, polling_error = {}, None
    try:
        for job in plan["jobs"]:
            kind = job.get("kind", "job")
            route = "/v1/formations" if kind == "formation" else "/v1/jobs"
            entry = {"spec": job["spec"], "idempotency_key": f'inference-performance-{run}-{job["label"]}',
                     "id": None}
            if kind == "formation":
                entry["kind"] = "formation"
            submissions.append(entry)
            save_ledger(ledger, submissions)
            created = pilot.api("POST", route, {key: entry[key] for key in ("spec", "idempotency_key")})
            entry["id"] = resource_id(created["id"])
            identifiers.append((entry["id"], kind))
            save_ledger(ledger, submissions)
            print(f'{job["label"]}: {created["id"]} {created.get("status")}', flush=True)
        for identifier, kind in identifiers:
            finished_by_id[identifier] = wait(pilot, identifier, evidence, deadline, kind=kind)
    except (Exception, KeyboardInterrupt) as error:
        observed = {}
        try:
            cancel(pilot, ledger, observed=observed, evidence=evidence)
        except CONTROLLER_ERRORS as cleanup:
            print(f"Cancellation incomplete: {cleanup}", file=sys.stderr)
        for identifier, job in observed.items():
            if identifier not in finished_by_id:
                finished_by_id[identifier] = job
                if job.get("kind") != "formation":
                    try:
                        write_json(evidence / f"{identifier}-job.json", job)
                    except CONTROLLER_ERRORS as cleanup:
                        print(f"Could not write {identifier}-job.json: {cleanup}", file=sys.stderr)
        # Reconcile any job IDs recovered into the ledger during cancel().
        if ledger.is_file():
            try:
                recovered_by_key = {
                    entry["idempotency_key"]: entry["id"]
                    for entry in read_json(ledger)
                    if isinstance(entry, dict) and entry.get("id") and entry.get("idempotency_key")
                }
            except CONTROLLER_ERRORS as cleanup:
                print(f"Could not read ledger during cleanup: {cleanup}", file=sys.stderr)
            else:
                for entry in submissions:
                    if entry["id"] is None and entry["idempotency_key"] in recovered_by_key:
                        entry["id"] = recovered_by_key[entry["idempotency_key"]]
        polling_error = error
    reports, failures = [], []
    for entry, spec in zip(submissions, plan["jobs"]):
        identifier = entry.get("id")
        job = finished_by_id.get(identifier) if identifier else None
        if job is None:
            continue
        if job["status"] != "succeeded":
            failures.append(f'{spec["label"]}: {job["status"]}')
            # a failed run's logs are what explain it; losing them must not hide the failure itself
            for suffix, member_job in (("", job.get("leader_job") or job),
                                       ("-worker", job.get("worker_job"))):
                if not member_job:
                    continue
                run_id = (member_job.get("runs") or [{}])[-1].get("id")
                if run_id:
                    try:
                        keep_logs(pilot, resource_id(run_id), spec["label"] + suffix, evidence,
                                  exports=(suffix == ""))
                    except CONTROLLER_ERRORS as error:
                        failures.append(f'{spec["label"]}{suffix}: logs not kept: {error}')
            continue
        try:
            target_job = job.get("leader_job") or job
            reports.append(collect(pilot, target_job, plan, spec["label"], evidence))
            worker_job = job.get("worker_job")
            worker_run_id = ((worker_job or {}).get("runs") or [{}])[-1].get("id")
            if worker_run_id:
                keep_logs(pilot, resource_id(worker_run_id), f'{spec["label"]}-worker', evidence, exports=False)
        except Exception as error:
            failures.append(f'{spec["label"]}: collection failed: {error}')
    if polling_error is not None:
        failures.append(f"Controller interrupted: {polling_error}")
    report = off_main(plan.get("pull_requests", {}), plan.get("branches")) + "\n".join(reports)
    if failures:
        report += "\n## Incomplete jobs or evidence\n\n" + "\n".join("- " + error for error in failures) + "\n"
    (evidence / "summary.md").write_text(report, encoding="utf-8")
    if os.environ.get("GITHUB_STEP_SUMMARY"):
        with open(os.environ["GITHUB_STEP_SUMMARY"], "a", encoding="utf-8") as stream:
            stream.write(report)
    print(report)
    if polling_error is not None:
        raise polling_error
    if failures:
        raise RuntimeError("performance jobs did not succeed: " + "; ".join(failures))


def native_plan():
    plan = json.loads(os.environ["SKIPPY_PERFORMANCE_PLAN"])
    if capture(["git", "rev-parse", "HEAD"]).strip() != plan["harness"]:
        raise ValueError("harness checkout differs from the admitted harness commit")
    labels = {arm["label"]: arm["sha"] for arm in plan["arms"]}
    expected = arms(labels["candidate"], labels.get("baseline"), labels.get("reference"),
                    labels.get("baseline-reference"))
    if plan.get("backend") not in BACKENDS:
        raise ValueError(f'performance plan backend {plan.get("backend")!r} has no entry in the table')
    if (plan["arms"] != expected or plan["models"] != models(plan["models"])
            or type(plan.get("trace")) is not bool or type(plan.get("split", False)) is not bool):
        raise ValueError("performance plan arms, models, trace or split flag are malformed")
    if plan.get("split") and any(arm["kind"] != "skippy" for arm in plan["arms"]):
        raise ValueError("split performance plan supports Skippy arms only")
    comparison(plan["arms"], plan.get("servers"))
    return plan


def _require_model_memory(plan, entry, host, key):
    available = entry["free_memory"](host)
    required = sum(file["size"] for file in fixture(key)["files"]) + entry["reserve_gib"] * 1024**3
    if available < required:
        raise ValueError(
            f"{key}: insufficient {plan['backend']} free memory for weights and reserve "
            f"(available {available / 1024**3:.1f} GiB, required {required / 1024**3:.1f} GiB)"
        )


def toolcheck():
    """The backend's tool check and memory check, before any build spends an hour on an unsuitable host."""
    plan = native_plan()
    entry = BACKENDS[plan["backend"]]
    check = entry["tool_check"]
    if callable(check):
        check()
    else:
        command(check, timeout=120, capture_stdout=True)
    host = entry["facts"]()
    for key in plan["models"]:
        _require_model_memory(plan, entry, host, key)


def build_arm(label):
    plan = native_plan()
    arm = next((arm for arm in plan["arms"] if arm["label"] == label), None)
    if arm is None:
        raise ValueError(f"{label} is not an arm of the admitted plan")
    BUILT.mkdir(parents=True, exist_ok=True)
    log = WORK / f"build-{label}.log"
    try:
        write_json(BUILT / f"{label}.json", build(arm, log, plan["backend"]))
    finally:
        # Copied at once, failed or not: a failed build ends the job.
        if log.is_file():
            (artifacts() / log.name).write_bytes(log.read_bytes())


def ready(server, seconds):
    deadline = time.monotonic() + seconds
    while time.monotonic() < deadline:
        if server.poll() is not None:
            raise RuntimeError("server exited before it was ready; inspect its log")
        try:
            curl([ENDPOINT + "/v1/models"], 5)
            return
        except subprocess.CalledProcessError:
            time.sleep(2)
    raise RuntimeError("server did not become ready")


def traced(built, help_text, args, applied, missing, trace):
    """Debug telemetry for a diagnostic pass, its spans and gauges as OTLP/JSON lines."""
    if built["kind"] == "skippy" and supports(help_text, "--telemetry-level"):
        args += ["--telemetry-level", "debug"]
        applied["telemetry_level"] = "debug"
    else:
        missing.append("--telemetry-level")
    return {"SKIPPY_TELEMETRY_OTLP_FILE": str(trace.parent / f"{trace.name}.otlp.jsonl"),
            "SKIPPY_TELEMETRY_OTLP_METRICS_FILE": str(trace.parent / f"{trace.name}.metrics.jsonl")}


COMPETING_PROCESSES = frozenset({
    "cargo", "rustc", "clang", "clang++", "lld", "skippy", "llama-server", "llama-cli", "models_bench",
})
IOSURFACE_ERROR_RE = re.compile(r"IOSurfaceSharedEventAddEventListener|kIOSurface")


def check_idle_host(*, max_load=2.0, max_proc_cpu=40.0):
    """Fail fast if CPU load or competing build/inference workloads are active on this host."""
    load_1m = os.getloadavg()[0]
    if load_1m >= max_load:
        raise RuntimeError(f"host is not idle: 1-minute load average {load_1m:.2f} >= {max_load:.2f}")
    rows_text = capture(["ps", "-axo", "pid=,pcpu=,comm="])
    self_pid = os.getpid()
    for row in rows_text.splitlines():
        parts = row.strip().split(None, 2)
        if len(parts) != 3:
            continue
        pid_text, cpu_text, comm = parts
        try:
            pid = int(pid_text)
            cpu = float(cpu_text)
        except ValueError:
            continue
        if pid == self_pid:
            continue
        name = Path(comm).name.lower()
        if name in COMPETING_PROCESSES:
            raise RuntimeError(f"host is not idle: competing process {name} (pid={pid}, cpu={cpu:.1f}%)")
        if cpu >= max_proc_cpu:
            raise RuntimeError(f"host is not idle: busy process {name} (pid={pid}, cpu={cpu:.1f}%)")
    return load_1m


class _CorunSession:
    """Runs a synchronized co-runner alongside one benchmark point via ready/start handshakes."""

    def __init__(self, command_template, directory, label):
        self.directory = directory
        self.ready_file = directory / f"{label}.ready"
        self.start_file = directory / f"{label}.start"
        self.output_file = directory / f"{label}.json"
        self.log_file = directory / f"{label}.log"
        for path in (self.ready_file, self.start_file, self.output_file):
            path.unlink(missing_ok=True)
        substitutions = {
            "{ready_file}": str(self.ready_file),
            "{start_file}": str(self.start_file),
            "{output_file}": str(self.output_file),
        }
        cmd, used = [], set()
        for token in command_template:
            replaced = token
            for key, value in substitutions.items():
                if key in replaced:
                    replaced = replaced.replace(key, value)
                    used.add(key)
            cmd.append(replaced)
        if "{ready_file}" not in used and "--ready-file" not in cmd:
            cmd += ["--ready-file", str(self.ready_file)]
        if "{start_file}" not in used and "--start-file" not in cmd:
            cmd += ["--start-file", str(self.start_file)]
        if "{output_file}" not in used and "--output" not in cmd:
            cmd += ["--output", str(self.output_file)]
        self.command = cmd
        self.process = None
        self._stream = None
        self.active_across_point = None

    def start_and_wait_ready(self, timeout=180):
        self.directory.mkdir(parents=True, exist_ok=True)
        self._stream = self.log_file.open("wb")
        self.process = start(self.command, None, stdin=subprocess.DEVNULL,
                             stdout=self._stream, stderr=self._stream)
        deadline = time.monotonic() + timeout
        while time.monotonic() < deadline:
            if self.ready_file.is_file():
                self.start_file.write_text("go\n", encoding="utf-8")
                return
            if self.process.poll() is not None:
                raise RuntimeError(
                    f"co-runner exited before signaling ready (rc={self.process.returncode}); see {self.log_file}"
                )
            time.sleep(0.05)
        raise RuntimeError(f"co-runner did not signal ready within {timeout}s; see {self.log_file}")

    def finish(self):
        try:
            if self.process is not None:
                self.active_across_point = self.process.poll() is None
                stop(self.process)
        finally:
            if self._stream is not None:
                self._stream.close()
                self._stream = None

    def report(self, memory):
        out = {
            "command": self.command,
            "log": str(self.log_file),
            "active_across_point": self.active_across_point,
            "returncode": self.process.returncode if self.process is not None else None,
        }
        if memory is not None:
            out["memory"] = memory
        if self.output_file.is_file():
            out["output"] = read_json(self.output_file)
        return out


def measure(built, help_text, model, inputs, key, index, server, shape, output, trace=None,
            prefixes=("MTL",), backend=None, *, extra_env=None, corun_cmd=None, extra_args=None,
            aiperf_root=None, kv_cache_root=None):
    """`index` is the round, or None for a diagnostic pass that writes `trace`."""
    coordinate = f'{inputs["repo"]}@{inputs["revision"]}'
    context = model_context(shape, server, inputs["trained_context"])
    beyond = [point["id"] for point in server["points"]
              if "dataset" not in point and request_tokens(point) > context]
    if beyond:
        raise ValueError(f'{key} was trained on {context} tokens, fewer than {", ".join(beyond)} sends')
    pass_name = "trace" if index is None else f"r{index + 1}"
    name = f'{key}-{pass_name}-{built["label"]}-{server["id"]}'
    kv_cache_dir = None
    if built["kind"] == "skippy":
        kv_base = WORK / "kv-cache" if kv_cache_root is None else kv_cache_root
        kv_cache_dir = (kv_base / name).resolve()
        shutil.rmtree(kv_cache_dir, ignore_errors=True)
        kv_cache_dir.mkdir(parents=True, exist_ok=True)
    args, applied, missing = server_args(built, help_text, model, coordinate, context, server,
                                         kv_cache_dir=kv_cache_dir, extra_args=extra_args)
    overrides = {}
    if trace is not None:
        trace.parent.mkdir(parents=True, exist_ok=True)
        overrides.update(traced(built, help_text, args, applied, missing, trace))
    if kv_cache_dir is not None:
        overrides["SKIPPY_KV_CACHE_DISK_DIR"] = str(kv_cache_dir)
    if extra_env:
        overrides.update(extra_env)
    overrides = overrides or None
    output.mkdir(parents=True, exist_ok=True)
    aiperf_base = WORK / "aiperf" if aiperf_root is None else aiperf_root
    log = output / f"{name}.log"
    samples = []
    try:
        with log.open("wb") as stream:
            process = start(args, overrides, stdin=subprocess.DEVNULL, stdout=stream, stderr=stream)
            try:
                ready(process, 900)
                offload(log, prefixes)
                # what this model needs beyond its weights on this server, so a later plan can size its host
                memory = memory_figures(log, prefixes)
                for point in server["points"]:
                    if point.get("restart_before"):
                        stop(process)
                        process = start(args, overrides, stdin=subprocess.DEVNULL, stdout=stream, stderr=stream)
                        ready(process, 900)
                        offload(log, prefixes)
                        memory = memory_figures(log, prefixes)
                    warmup = point.get("warmup_requests", shape["warmup_requests"])
                    corun = (
                        _CorunSession(corun_cmd, output / f"{name}-{point['id']}-corun", "corun")
                        if corun_cmd else None
                    )
                    corun_memory = None
                    try:
                        if corun is not None:
                            corun.start_and_wait_ready()
                        with MemoryMonitor(getattr(process, "pid", None)) as monitor, \
                                (MemoryMonitor(getattr(corun.process, "pid", None)) if corun is not None
                                 else nullcontext()) as corun_monitor:
                            metrics, rejected = run_point(ENDPOINT, point, coordinate, inputs["tokenizer_path"],
                                                          warmup, aiperf_base / name / point["id"],
                                                          may_reject=may_reject(built, server, point), server_log=log,
                                                          rate=request_rate(point, backend), context=context)
                        if corun_monitor is not None:
                            corun_memory = corun_monitor.summary()
                    finally:
                        if corun is not None:
                            corun.finish()
                    # A rejection is the answer of a server that is still serving; one that died is a fault.
                    if rejected is not None and process.poll() is not None:
                        raise RuntimeError("server exited while it was rejecting requests; inspect its log")
                    process_memory = monitor.summary()
                    sample_memory = {**memory, "process": process_memory} if process_memory is not None else dict(memory)
                    sample = {"model": key, "round": None if index is None else index + 1,
                              "arm": built["label"],
                              "server": server["id"], "point": point["id"], "applied": applied,
                              "unsupported": missing, "metrics": metrics, "rejected": rejected,
                              "memory": sample_memory}
                    if corun is not None:
                        sample["corun"] = corun.report(corun_memory)
                    samples.append(sample)
            finally:
                stop(process)
    finally:
        if kv_cache_dir is not None:
            shutil.rmtree(kv_cache_dir, ignore_errors=True)
    return samples


def artifacts():
    output = Path(os.environ["JIANYANG_ARTIFACT_DIR"])
    output.mkdir(parents=True, exist_ok=True)
    return output


HOST_FACTS = WORK / "host.json"


def _is_split_worker(plan):
    return bool(plan.get("split")) and split_role() == "worker"


def start_measurement():
    """Check every arm before any round, so a variant whose flag an arm lacks fails before
    anything is measured, and write the record the later steps add to."""
    if os.geteuid() == 0:
        raise ValueError("native inference must not execute as root")
    plan = native_plan()
    split = bool(plan.get("split"))
    worker = _is_split_worker(plan)
    worker_node = split_peers()[1]["node"] if split else None
    entry = BACKENDS[plan["backend"]]
    built = [read_json(BUILT / f'{arm["label"]}.json') for arm in plan["arms"]]
    if [(arm["label"], arm["sha"]) for arm in built] != [(arm["label"], arm["sha"]) for arm in plan["arms"]]:
        raise ValueError("built arms differ from the admitted plan")
    for arm in built:
        if digest(Path(arm["binary"])) != arm["binary_sha256"]:
            raise ValueError(f'{arm["label"]} binary changed after it was built')
    shape, helps = scenario(plan.get("servers")), {arm["label"]: capabilities(arm) for arm in built}
    for arm in built:
        if split:
            require_split_capabilities(arm, helps[arm["label"]], worker=worker)
        for server in shape["servers"]:
            server_flags(arm, helps[arm["label"]], server)
    write_json(HELPS, helps)
    host = {"node": os.environ.get("JIANYANG_NODE"), "backend": plan["backend"], **entry["facts"]()}
    if split:
        host["split"] = True
        host["worker_node"] = worker_node
    write_json(HOST_FACTS, host)
    if worker:
        return
    record = {"schema_version": 1, "harness": plan["harness"], "scenario_sha256": digest(SCENARIO),
              "started_at": datetime.now(timezone.utc).isoformat(timespec="seconds"),
              "host": host, "arms": built, "rounds": plan["rounds"], "models": {}, "samples": []}
    if plan["trace"]:
        # Tracing slows the arm it runs on, so its samples never join the comparison.
        record["diagnostic"] = {"telemetry": "debug", "arm": "candidate", "samples": [], "failures": []}
        TRACES.mkdir(parents=True, exist_ok=True)
    write_json(artifacts() / RECORD, record)


def prepare_model(key):
    plan = native_plan()
    if key not in plan["models"]:
        raise ValueError(f"{key} is not a model of the admitted plan")
    worker = _is_split_worker(plan)
    entry = BACKENDS[plan["backend"]]
    record = None if worker else read_json(artifacts() / RECORD)
    host = read_json(HOST_FACTS) if worker else record["host"]
    inputs = fixture(key)
    _require_model_memory(plan, entry, host, key)
    model = admit_model(key, inputs)
    # the plan was checked against trained_context; verify weights against gguf_context_length when pinned
    expected_context = inputs.get("gguf_context_length", inputs["trained_context"])
    header_context = trained_context(model)
    if header_context != expected_context:
        raise ValueError(f'{key}: its GGUF header says {header_context} tokens, '
                         f'its pin says {expected_context}')
    inputs = {**inputs, "tokenizer_path": str(tokenizer(inputs))}
    MODELS.mkdir(parents=True, exist_ok=True)
    write_json(MODELS / f"{key}.json", {"model": str(model), "inputs": inputs})
    if not worker:
        record["models"][key] = {"repo": inputs["repo"], "revision": inputs["revision"], "files": inputs["files"],
                                 "trained_context": inputs["trained_context"]}
        write_json(artifacts() / RECORD, record)


def measure_step(key, label, server_id, round_number=None):
    """One arm on one server for one round, or the candidate's diagnostic pass without a round."""
    plan = native_plan()
    shape = scenario(plan.get("servers"))
    server = next((server for server in shape["servers"] if server["id"] == server_id), None)
    diagnostic = round_number is None
    if (server is None or label not in {arm["label"] for arm in plan["arms"]}
            or not diagnostic and not 1 <= round_number <= plan["rounds"]
            or diagnostic and (not plan["trace"] or label != "candidate")):
        raise ValueError(f"{label} on {server_id} is not a step of the admitted plan")
    split = bool(plan.get("split"))
    worker = _is_split_worker(plan)
    output = artifacts()
    record = None if worker else read_json(output / RECORD)
    prepared = read_json(MODELS / f"{key}.json")
    try:
        if split:
            samples = measure_split(
                read_json(BUILT / f"{label}.json"), read_json(HELPS)[label], Path(prepared["model"]),
                prepared["inputs"], key, None if diagnostic else round_number - 1, server, shape, output,
                work=WORK, harness_sha=plan["harness"], ready_fn=ready, traced_fn=traced,
                trace=TRACES / f"{key}-{server_id}" if diagnostic else None,
                prefixes=BACKENDS[plan["backend"]]["device_prefixes"], backend=plan["backend"])
        else:
            samples = measure(
                read_json(BUILT / f"{label}.json"), read_json(HELPS)[label], Path(prepared["model"]),
                prepared["inputs"], key, None if diagnostic else round_number - 1, server, shape,
                output, trace=TRACES / f"{key}-{server_id}" if diagnostic else None,
                prefixes=BACKENDS[plan["backend"]]["device_prefixes"], backend=plan["backend"])
    except (OSError, ValueError, KeyError, RuntimeError, subprocess.SubprocessError) as error:
        if not diagnostic:
            raise
        if worker:
            return
        # The trace pass only looks inside the measured run: a failed one is reported, not fatal.
        record["diagnostic"]["failures"].append(f"{key}/{server_id}: {error}")
        write_json(output / RECORD, record)
        return
    if not worker:
        (record["diagnostic"] if diagnostic else record)["samples"] += samples
        write_json(output / RECORD, record)


def finish_measurement():
    """Archive what the steps measured; the job runs it after a failure too."""
    output = artifacts()
    if (WORK / "aiperf").is_dir():
        with tarfile.open(output / "aiperf.tar.gz", "w:gz") as archive:
            archive.add(WORK / "aiperf", arcname="aiperf")
    if TRACES.is_dir():
        trace_archive = output / "traces.tar.gz"
        try:
            with tarfile.open(trace_archive, "w:gz") as archive:
                archive.add(TRACES, arcname="traces")
        except (OSError, tarfile.TarError) as error:
            trace_archive.unlink(missing_ok=True)
            record_path = output / RECORD
            pending_record = output / f"{RECORD}.pending"
            try:
                record = read_json(record_path)
                diagnostic = record.setdefault("diagnostic", {})
                diagnostic.setdefault("failures", []).append(f"traces.tar.gz: {error}")
                write_json(pending_record, record)
                pending_record.replace(record_path)
            except (OSError, ValueError) as rewrite_error:
                pending_record.unlink(missing_ok=True)
                print(
                    f"Could not record trace archive failure in {RECORD}: {rewrite_error}",
                    file=sys.stderr,
                )


def _assert_no_iosurface_errors(directory):
    for log_path in sorted(directory.rglob("*.log")):
        text = log_path.read_text(encoding="utf-8", errors="replace")
        if match := IOSURFACE_ERROR_RE.search(text):
            raise RuntimeError(f"IOSurface error ({match[0]}) found in {log_path}")


def run_local(spec_path, output, *, skip_idle_check=False, rounds_override=None, trace_only=False):
    """Execute an interleaved local multi-arm comparison using existing `measure` and `traced`."""
    if os.geteuid() == 0:
        raise ValueError("native inference must not execute as root")
    spec = read_json(spec_path)
    load_1m = None if skip_idle_check else check_idle_host()
    binary = Path(spec["binary"]).resolve()
    backend = spec.get("backend", "metal")
    entry = BACKENDS[backend]
    model_path = Path(spec["model"]).resolve()
    model_key = spec.get("model_key", model_path.stem)
    coordinate = spec.get("coordinate", f"local/{model_key}@local")
    repo, _, revision = coordinate.partition("@")
    inputs = {
        "repo": repo,
        "revision": revision or "local",
        "trained_context": spec["trained_context"],
        "tokenizer_path": str(Path(spec["tokenizer_path"]).resolve()),
    }
    head_sha = capture(["git", "rev-parse", "HEAD"]).strip()
    built_base = {
        "kind": "skippy",
        "sha": head_sha,
        "binary": str(binary),
        "binary_sha256": digest(binary),
    }
    help_text = capabilities({**built_base, "label": "local"})
    shape = {
        "context_per_lane": spec.get("context_per_lane", 4096),
        "warmup_requests": spec.get("warmup_requests", 2),
        "servers": [arm["server"] for arm in spec["arms"]],
    }
    rounds = int(rounds_override if rounds_override is not None else spec.get("rounds", 3))
    output.mkdir(parents=True, exist_ok=True)
    logs_dir = output / "logs"
    traces_dir = output / "traces"
    aiperf_dir = output / "aiperf"
    kv_dir = output / "kv-cache"
    record = {
        "schema_version": 1,
        "harness": head_sha,
        "started_at": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "host": {"idle_load_1m": load_1m, "backend": backend, **entry["facts"]()},
        "arms": [{**built_base, "label": arm["label"]} for arm in spec["arms"]],
        "rounds": rounds,
        "models": {model_key: {"repo": inputs["repo"], "revision": inputs["revision"],
                               "trained_context": inputs["trained_context"]}},
        "samples": [],
        "diagnostic": {"telemetry": "debug", "samples": [], "failures": []},
    }
    write_json(output / RECORD, record)
    if not trace_only:
        for index in range(rounds):
            for arm in round_order(spec["arms"], index):
                arm_built = {**built_base, "label": arm["label"]}
                samples = measure(
                    arm_built, help_text, model_path, inputs, model_key, index, arm["server"],
                    shape, logs_dir, prefixes=entry["device_prefixes"], backend=backend,
                    extra_env=arm.get("extra_env"), corun_cmd=arm.get("corun_cmd"),
                    extra_args=arm.get("extra_args"), aiperf_root=aiperf_dir, kv_cache_root=kv_dir,
                )
                record["samples"] += samples
                write_json(output / RECORD, record)
    for arm in spec.get("trace_arms") or [a for a in spec["arms"] if a.get("trace")]:
        arm_built = {**built_base, "label": arm["label"]}
        server = arm["server"]
        trace_prefix = traces_dir / f'{model_key}-{arm["label"]}-{server["id"]}'
        samples = measure(
            arm_built, help_text, model_path, inputs, model_key, None, server, shape, logs_dir,
            trace=trace_prefix, prefixes=entry["device_prefixes"], backend=backend,
            extra_env=arm.get("extra_env"), corun_cmd=arm.get("corun_cmd"),
            extra_args=arm.get("extra_args"), aiperf_root=aiperf_dir, kv_cache_root=kv_dir,
        )
        record["diagnostic"]["samples"] += samples
        write_json(output / RECORD, record)
    _assert_no_iosurface_errors(logs_dir)
    if traces_dir.is_dir():
        with tarfile.open(output / "traces.tar.gz", "w:gz") as archive:
            archive.add(traces_dir, arcname="traces")
    summary_rows = summarize(record["samples"])
    write_json(output / "summary.json", summary_rows)
    return record


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    actions = parser.add_subparsers(dest="action", required=True)
    for name in ("admit", "dispatch"):
        actions.add_parser(name).add_argument("evidence", type=Path)
    actions.add_parser("cancel").add_argument("ledger", type=Path)
    actions.add_parser("toolcheck")
    actions.add_parser("build").add_argument("arm")
    local_parser = actions.add_parser("local")
    local_parser.add_argument("--spec", required=True, type=Path)
    local_parser.add_argument("--output", required=True, type=Path)
    local_parser.add_argument("--rounds", type=int, default=None)
    local_parser.add_argument("--skip-idle-check", action="store_true")
    local_parser.add_argument("--trace-only", action="store_true")
    step = actions.add_parser("step").add_subparsers(dest="step", required=True)
    step.add_parser("start")
    step.add_parser("model").add_argument("model")
    measured = step.add_parser("measure")
    for name in ("model", "round", "arm", "server"):
        measured.add_argument(name, type=int if name == "round" else str)
    traced_pass = step.add_parser("trace")
    for name in ("model", "server"):
        traced_pass.add_argument(name)
    step.add_parser("finish")
    args = parser.parse_args()
    if args.action == "admit":
        admit(args.evidence)
    elif args.action == "dispatch":
        dispatch(args.evidence)
    elif args.action == "cancel":
        cancel(Pilot(), args.ledger)
    elif args.action == "toolcheck":
        toolcheck()
    elif args.action == "build":
        build_arm(args.arm)
    elif args.action == "local":
        run_local(args.spec, args.output, skip_idle_check=args.skip_idle_check,
                  rounds_override=args.rounds, trace_only=args.trace_only)
    elif args.step == "start":
        start_measurement()
    elif args.step == "model":
        prepare_model(args.model)
    elif args.step == "measure":
        measure_step(args.model, args.arm, args.server, args.round)
    elif args.step == "trace":
        measure_step(args.model, "candidate", args.server)
    else:
        finish_measurement()


if __name__ == "__main__":
    try:
        with cancel_on_signal():
            main()
    except (OSError, ValueError, KeyError, TypeError, RuntimeError, subprocess.SubprocessError,
            KeyboardInterrupt) as error:
        traceback.print_exc()
        sys.exit(str(error))
