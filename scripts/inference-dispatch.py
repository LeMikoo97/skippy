#!/usr/bin/env python3
"""Dispatch source-pinned inference qualification and retain native job evidence."""

import argparse
import json
import os
import re
import subprocess
import sys
import tempfile
import time
from http.client import IncompleteRead
from pathlib import Path
from urllib.error import URLError

from lib.ci_artifacts import read_json, write_json
from lib.ci_process import cancel_on_signal
from lib.inference_ladder import matrix, plan
from lib.inference_nightly_metrics import collect_measurements
from lib.inference_host import HOST_UNAVAILABLE_EXIT
from lib.inference_logs import NativeLogs
from lib.inference_outcome import PASSED, InfrastructureError, classify, record as record_outcome
from lib.inference_peer_evidence import verify_split_peer
from lib.inference_throughput import collect
from lib.jy_qualification import Pilot, PilotHTTPError, placement, transient

TERMINAL = {"succeeded", "failed", "cancelled", "expired"}
FAILURE = TERMINAL - {"succeeded"}
# A job JY blocks (for example on an unlinked Hugging Face token) never starts
# on its own. Allow a short grace for the block to clear, then stop waiting.
BLOCKED_GRACE = 600
UNREADABLE = (ConnectionError, TimeoutError, URLError, IncompleteRead, PilotHTTPError,
              json.JSONDecodeError)


def unjudged(job):
    """Whether the lab, not the candidate, ended this job.

    A cancelled job was stopped from outside. An expired job that never
    started was never claimed; one that started overran its native lease,
    which a hanging candidate also causes, so that remains a failure.
    """
    status = job["status"]
    return (status == "cancelled" or (status == "expired" and not job.get("attempts"))
            or (status == "failed" and host_unavailable(job)))


def host_unavailable(job):
    """Whether native execution reported the Spark itself was not ready."""
    runs = job.get("runs") or []
    last = runs[-1] if runs else {}
    return (last.get("exit_code") == HOST_UNAVAILABLE_EXIT
            or f"exited with code {HOST_UNAVAILABLE_EXIT}" in str(last.get("error") or ""))


def unjudged_member(pilot, formation, deadline):
    """A split formation failed because one member's Spark was not ready."""
    for member in (formation or {}).get("members", []):
        if member.get("status") not in FAILURE:
            continue
        try:
            job = pilot.api("GET", f"/v1/jobs/{resource_id(member.get('job_id'))}", status_deadline=deadline)
        except (ValueError, *UNREADABLE):
            continue
        if unjudged(job):
            return member.get("role") or job.get("formation_role") or "member"
    return None


def resource_id(identifier):
    if not isinstance(identifier, str) or not re.fullmatch(r"[a-zA-Z0-9_]+", identifier):
        raise ValueError("invalid JY resource id")
    return identifier


def cancel_path(pilot, identifier):
    resource_id(identifier)
    if identifier.startswith("frm_"):
        formation = identifier
    else:
        job = pilot.api("GET", f"/v1/jobs/{identifier}")
        formation = job.get("formation_id")
        if formation is None:
            return None if job.get("status") in TERMINAL else f"/v1/jobs/{identifier}/cancel"
    formation = resource_id(formation)
    group = pilot.api("GET", f"/v1/formations/{formation}")
    members = group.get("members")
    return (None if members and all(member.get("status") in TERMINAL for member in members)
            else f"/v1/formations/{formation}/cancel")


def cancel(pilot, ledger):
    errors = []
    for identifier in read_json(ledger):
        try:
            path = cancel_path(pilot, identifier)
            if path:
                pilot.api("POST", path, replayable=True)
        except (OSError, ValueError, KeyError, RuntimeError, subprocess.SubprocessError) as error:
            if "already_terminal" not in str(error):
                errors.append(str(error))
    if errors:
        raise RuntimeError("\n".join(errors))


def launch(pilot, path, body, deadline, split):
    attempt = 0
    resend = False
    while time.monotonic() < deadline:
        # Resend an unanswered launch unchanged: JY may already hold the job
        # under its idempotency key, so the placement must not move.
        if split and not resend:
            try:
                inventory = pilot.api("GET", "/v1/agents")
            except UNREADABLE as error:
                if not transient(error):
                    raise
                print(f"JY inventory unavailable; retrying: {error}", flush=True)
                time.sleep(15)
                continue
            try:
                leader, worker = placement(inventory, os.environ.get("RUNNER_NAME", ""),
                                           attempt, body["ref"])
            except ValueError as error:
                print(f"Waiting for Sparks: {error}", flush=True)
                time.sleep(15)
                continue
            body["inputs"].update(leader_node=leader, worker_node=worker)
            attempt += 1
        try:
            # The idempotency key makes a resent launch return the same job.
            return pilot.api("POST", path, body, replayable=True)
        except (RuntimeError, OSError, json.JSONDecodeError) as error:
            resend = transient(error)
            if resend:
                print(f"JY unavailable while launching; retrying: {error}", flush=True)
            elif "role_unplaceable" in str(error):
                print(f"Waiting for an atomic Spark pair: {error}", flush=True)
            else:
                raise
            time.sleep(15)
    raise InfrastructureError("JY qualification timed out waiting for placement")


def wait(pilot, handle, row, sha, output, deadline, execution_seconds=None):
    logs = NativeLogs(pilot, row, output)
    phase = "waiting for native execution" if execution_seconds is not None else "waiting for completion"
    blocked_since = None
    while time.monotonic() < deadline:
        # The native job keeps running while JY is unreachable. A control
        # plane outage only delays reading its status, until the deadline.
        try:
            if handle.startswith("frm_"):
                formation = pilot.api("GET", f"/v1/formations/{handle}", status_deadline=deadline)
                leader = next((member for member in formation["members"]
                               if member.get("role") == "leader"), {})
                handle = resource_id(leader.get("job_id"))
            job = pilot.api("GET", f"/v1/jobs/{handle}", status_deadline=deadline)
            write_json(output / f"{row}-job.json", job)
            formation = None
            if job.get("formation_id"):
                formation_id = resource_id(job["formation_id"])
                formation = pilot.api("GET", f"/v1/formations/{formation_id}", status_deadline=deadline)
                write_json(output / f"{row}-formation.json", formation)
        except UNREADABLE as error:
            if not transient(error):
                raise
            print(f"{row}: JY status unavailable; still waiting: {error}", flush=True)
            time.sleep(15)
            continue
        status = job["status"]
        members = (formation or {}).get("members", [])
        if status == "blocked" or any(member.get("status") == "blocked" for member in members):
            blocked_since = blocked_since if blocked_since is not None else time.monotonic()
            if time.monotonic() - blocked_since >= BLOCKED_GRACE:
                detail = job.get("status_detail") or next(
                    (member.get("status_detail") for member in members if member.get("status_detail")),
                    "no detail")
                raise InfrastructureError(f"{row}: JY blocked the job: {detail}")
        else:
            blocked_since = None
        # Start the PR execution clock once either split member starts. The
        # native lease still enforces its 30-minute limit plus 60-second grace;
        # a long queue must not make the controller cancel that lease early.
        if execution_seconds is not None and (
                status == "running" or any(member.get("status") == "running"
                                          for member in (formation or {}).get("members", []))):
            deadline = time.monotonic() + execution_seconds
            execution_seconds = None
            phase = "during native execution"
            print(f"{row}: native execution started; controller budget 31 minutes", flush=True)
        finished = status in TERMINAL and (not formation or formation.get("status") in TERMINAL)
        logs.capture(job, formation, deadline, final=finished or status in FAILURE)
        if status in FAILURE and unjudged(job):
            raise InfrastructureError(f"{row} ended without a verdict: {status}")
        if status in FAILURE or (formation or {}).get("status") in FAILURE:
            member = unjudged_member(pilot, formation, deadline)
            if member:
                raise InfrastructureError(f"{row}: the split {member}'s Spark was not ready")
        if status in FAILURE:
            raise RuntimeError(f"{row} failed: {status}")
        if status == "succeeded":
            if job["repo_rev"] != sha:
                raise ValueError("JY result source SHA mismatch")
            if formation:
                if formation.get("status") in FAILURE:
                    raise RuntimeError("split formation failed")
                if formation.get("status") != "succeeded":
                    time.sleep(5)
                    continue
            return job
        time.sleep(15)
    raise InfrastructureError(f"JY qualification timed out {phase}")


def record(ledger, identifiers):
    with tempfile.NamedTemporaryFile(dir=ledger.parent, delete=False) as handle:
        temporary = Path(handle.name)
    try:
        write_json(temporary, identifiers)
        temporary.replace(ledger)
    finally:
        temporary.unlink(missing_ok=True)


def dispatch(pilot, profile, sha, output, configuration, collect_metrics=False, *, backend="cuda"):
    result = plan(profile, sha)
    if backend != "cuda":
        result["rows"] = matrix(profile, sha, backend=backend)
    if configuration is not None:
        result["rows"] = [row for row in result["rows"] if row["id"] == configuration]
        if len(result["rows"]) != 1:
            raise ValueError("configuration not in qualification plan")
    output.mkdir(parents=True, exist_ok=True)
    write_json(output / "plan.json", result)
    ledger = output / "jobs.json"
    identifiers = []
    record(ledger, identifiers)
    # The PR placement/queue budget is separate from its native execution
    # budget. Keep non-PR profiles' existing total deadline.
    deadline = time.monotonic() + (5400 if profile == "pr" else 21000)
    try:
        for row in result["rows"]:
            identity, mode = row["id"], row["mode"]
            model_key = identity.removeprefix("metal-").removesuffix(f"-{mode}")
            template = "inference-" + ("pr-" if profile == "pr" else "") + mode
            inputs = {"profile": profile, "model_key": model_key}
            if backend == "metal":
                template = "inference-metal-standalone"
            else:
                inputs["model"] = row["model"].split("/")[1]
            run_id = os.environ.get("GITHUB_RUN_ID", "local")
            attempt = os.environ.get("GITHUB_RUN_ATTEMPT", "1")
            body = {
                "ref": sha,
                "inputs": inputs,
                "idempotency_key": f"inference-{run_id}-{profile}-{attempt}-{identity}-{sha}",
            }
            launched = launch(pilot, f"/v1/repos/skippy/templates/{template}/launch", body,
                              deadline, mode == "split")
            handle = resource_id(launched.get("job_id"))
            identifiers.append(handle)
            record(ledger, identifiers)
            write_json(output / f"{identity}-launch.json", launched)
            job = wait(pilot, handle, identity, sha, output, deadline,
                       execution_seconds=1860 if profile == "pr" else None)
            if mode == "split":
                verify_split_peer(pilot, job, row, sha, profile, output)
            if collect_metrics:
                collect_measurements(pilot, job, row, sha, output, model_key, profile)
            elif profile == "pr":
                try:
                    collect(pilot, job, row, sha, output, model_key)
                except (OSError, ValueError, KeyError, TypeError, RuntimeError) as error:
                    print(f"{identity} smoke throughput unavailable: {error}", file=sys.stderr)
    except (Exception, KeyboardInterrupt) as error:
        outcome = classify(error)
        print(f"Qualification outcome: {outcome}: {error}", file=sys.stderr, flush=True)
        record_outcome(output, sha, configuration, outcome, error)
        try:
            cancel(pilot, ledger)
        except Exception as cleanup_error:
            print(f"JY cleanup failed: {cleanup_error}", file=sys.stderr)
        raise
    record_outcome(output, sha, configuration, PASSED)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    actions = parser.add_subparsers(dest="action", required=True)
    action = actions.add_parser("dispatch")
    action.add_argument("profile")
    action.add_argument("sha")
    action.add_argument("output", type=Path)
    action.add_argument("configuration", nargs="?")
    action.add_argument("--collect-metrics", "--collect-public", dest="collect_metrics", action="store_true")
    action.add_argument("--backend", choices=("cuda", "metal"), default="cuda")
    actions.add_parser("cancel").add_argument("ledger", type=Path)
    actions.add_parser("control-preflight")
    args = parser.parse_args()
    pilot = Pilot()
    if args.action == "dispatch":
        dispatch(pilot, args.profile, args.sha, args.output, args.configuration, args.collect_metrics,
                 backend=args.backend)
    elif args.action == "cancel":
        cancel(pilot, args.ledger)
    else:
        result = pilot.api("GET", "/v1/repos/skippy")
        print(f'JY repository access verified: {result["slug"]}')


if __name__ == "__main__":
    try:
        with cancel_on_signal():
            main()
    except (OSError, ValueError, KeyError, RuntimeError, subprocess.SubprocessError, KeyboardInterrupt) as error:
        sys.exit(str(error))
