#!/usr/bin/env python3
"""Dispatch source-pinned inference qualification and retain native job evidence."""

import argparse
import json
import math
import os
import re
import subprocess
import sys
import tempfile
import time
from pathlib import Path

from lib.ci_artifacts import read_json, write_json
from lib.ci_process import cancel_on_signal
from lib.inference_host import HOST_UNAVAILABLE_EXIT
from lib.inference_ladder import plan
from lib.inference_logs import NativeLogs
from lib.inference_outcome import PASSED, InfrastructureError, classify, record as record_outcome
from lib.inference_peer_evidence import verify_split_peer
from lib.inference_nightly_metrics import collect_nightly
from lib.inference_throughput import collect
from lib.jy_qualification import (CONTROL_ERRORS, QUEUED_PR_SPLIT_TEMPLATE, Pilot, placement,
                                  spark_candidates, transient)

TERMINAL = {"succeeded", "failed", "cancelled", "expired"}
FAILURE = TERMINAL - {"succeeded"}
PR_QUEUE_SECONDS = 5400
# A job JY blocks (for example on an unlinked Hugging Face token) never starts
# on its own. Allow a short grace for the block to clear, then stop waiting.
BLOCKED_GRACE = 600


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
        except (ValueError, *CONTROL_ERRORS):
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
    if members:
        if all(member.get("status") in TERMINAL for member in members):
            return None
    elif group.get("status") in TERMINAL:
        return None
    return f"/v1/formations/{formation}/cancel"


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
            except CONTROL_ERRORS as error:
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
            elif split and "role_unplaceable" in str(error):
                print(f"Waiting for an atomic Spark pair: {error}", flush=True)
            else:
                raise
            time.sleep(15)
    raise InfrastructureError("JY qualification timed out waiting for placement")


def queued_split_request(pilot, body, deadline):
    inventory = pilot.api("GET", "/v1/agents", status_deadline=deadline)
    candidates = list(spark_candidates(inventory, os.environ.get("RUNNER_NAME", "")))
    nodes = sorted({agent["node"] for agent in candidates})
    if len(nodes) < 2 or len(nodes) > 32:
        raise InfrastructureError(f"JY returned {len(nodes)} eligible Sparks; a formation pool needs 2 to 32")
    seconds = math.ceil(deadline - time.monotonic())
    if seconds < 60:
        raise InfrastructureError("JY qualification placement budget exhausted before launch")
    return {**body, "nodes": nodes, "wait": {"timeout_s": seconds, "same_network": True}}


def wait_for_formation_leader(pilot, formation_id, row, output, deadline):
    started = time.monotonic()
    previous_holds = None
    while time.monotonic() < deadline:
        delay = 15
        try:
            group = pilot.api("GET", f"/v1/formations/{formation_id}", status_deadline=deadline)
        except CONTROL_ERRORS as error:
            if not transient(error):
                raise
            print(f"{row}: JY formation status unavailable; still waiting: {error}", flush=True)
            delay = max(delay, getattr(error, "retry_after", None) or 0)
        else:
            if group.get("id") != formation_id:
                raise InfrastructureError(f"{row}: JY returned the wrong formation")
            write_json(output / f"{row}-formation.json", group)
            members = group["members"]
            wait_state = group.get("wait") or {}
            status = group["status"]
            holds = len(wait_state.get("holds") or [])
            if status != "waiting" or holds != previous_holds:
                write_json(output / f"{row}-placement.json", {
                    "formation_id": formation_id, "status": "placed" if members else status,
                    "observed_queue_seconds": round(time.monotonic() - started, 1),
                    "holds": holds, "nodes": [member.get("node") for member in members],
                })
            if members:
                leaders = [member for member in members if member.get("role") == "leader"]
                if len(leaders) != 1:
                    raise InfrastructureError(f"{row}: JY formation has no unique leader")
                return resource_id(leaders[0]["job_id"])
            if status != "waiting":
                raise InfrastructureError(f"{row}: JY placement ended without members ({status}): "
                                          f"{wait_state.get('detail') or 'no detail'}")
            if holds != previous_holds:
                print(f"{row}: JY formation {formation_id} waiting for placement ({holds} Sparks held)",
                      flush=True)
                previous_holds = holds
        time.sleep(min(delay, max(0, deadline - time.monotonic())))
    raise InfrastructureError(f"{row}: JY qualification timed out waiting for placement")


def wait(pilot, handle, row, sha, output, deadline, execution_seconds=None):
    expected_formation = handle if handle.startswith("frm_") else None
    if expected_formation:
        handle = wait_for_formation_leader(pilot, expected_formation, row, output, deadline)
    logs = NativeLogs(pilot, row, output)
    phase = "waiting for native execution" if execution_seconds is not None else "waiting for completion"
    blocked_since = None
    while time.monotonic() < deadline:
        # The native job keeps running while JY is unreachable. A control
        # plane outage only delays reading its status, until the deadline.
        try:
            job = pilot.api("GET", f"/v1/jobs/{handle}", status_deadline=deadline)
            if expected_formation and job.get("formation_id") != expected_formation:
                raise InfrastructureError(f"{row}: JY leader belongs to a different formation")
            write_json(output / f"{row}-job.json", job)
            formation = None
            if job.get("formation_id"):
                formation_id = resource_id(job["formation_id"])
                formation = pilot.api("GET", f"/v1/formations/{formation_id}", status_deadline=deadline)
                write_json(output / f"{row}-formation.json", formation)
        except CONTROL_ERRORS as error:
            if not transient(error):
                raise
            print(f"{row}: JY status unavailable; still waiting: {error}", flush=True)
            delay = max(15, getattr(error, "retry_after", None) or 0)
            time.sleep(min(delay, max(0, deadline - time.monotonic())))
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


def dispatch(pilot, profile, sha, output, configuration, collect_public=False, queue_pr_split=False):
    result = plan(profile, sha)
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
    deadline = time.monotonic() + (PR_QUEUE_SECONDS if profile == "pr" else 21000)
    try:
        for row in result["rows"]:
            identity, mode = row["id"], row["mode"]
            model_key = identity.removesuffix(f"-{mode}")
            template = "inference-" + ("pr-" if profile == "pr" else "") + mode
            queued = queue_pr_split and profile == "pr" and mode == "split"
            run_id = os.environ.get("GITHUB_RUN_ID", "local")
            attempt = os.environ.get("GITHUB_RUN_ATTEMPT", "1")
            body = {
                "ref": sha,
                "inputs": {"profile": profile, "model": row["model"].split("/")[1],
                           "model_key": model_key},
                "idempotency_key": f"inference-{run_id}-{profile}-{attempt}-{identity}-{sha}",
            }
            if queued:
                body = queued_split_request(pilot, body, deadline)
                template = QUEUED_PR_SPLIT_TEMPLATE
            launched = launch(pilot, f"/v1/repos/skippy/templates/{template}/launch", body,
                              deadline, mode == "split" and not queued)
            handle = resource_id((launched.get("formation_id") if queued else None)
                                 or launched.get("job_id"))
            identifiers.append(handle)
            record(ledger, identifiers)
            write_json(output / f"{identity}-launch.json", launched)
            if queued and (not launched.get("formation_id") or not handle.startswith("frm_")):
                raise InfrastructureError(f"{identity}: JY did not confirm a waiting-capable formation")
            job = wait(pilot, handle, identity, sha, output, deadline,
                       execution_seconds=1860 if profile == "pr" else None)
            if mode == "split":
                verify_split_peer(pilot, job, row, sha, profile, output)
            if collect_public:
                collect_nightly(pilot, job, row, sha, output, model_key, profile)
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
    action.add_argument("--collect-public", action="store_true")
    action.add_argument("--queue-pr-split", action="store_true")
    actions.add_parser("cancel").add_argument("ledger", type=Path)
    actions.add_parser("control-preflight")
    args = parser.parse_args()
    pilot = Pilot()
    if args.action == "dispatch":
        dispatch(pilot, args.profile, args.sha, args.output, args.configuration, args.collect_public,
                 args.queue_pr_split)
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
