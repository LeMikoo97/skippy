#!/usr/bin/env python3
"""Validate the inference ladder and admit source revisions to qualification."""

import argparse
import base64
import json
import os
import re
import subprocess
import sys
from pathlib import Path

from lib.ci_artifacts import read_json, write_json
from lib.ci_process import command
from lib.inference_ladder import matrix, plan
from lib.jy_qualification import QUEUED_PR_SPLIT_TEMPLATE

REPO = "Mesh-LLM/skippy"


def github(path):
    return json.loads(command(["gh", "api", path], overrides={"GH_TOKEN": os.environ["GH_TOKEN"]},
                              capture_stdout=True))


def detect_queued_pr_split(rows, sha):
    splits = [row for row in rows if row["profile"] == "pr" and row["mode"] == "split"]
    if not splits:
        return
    file = github(f"repos/{REPO}/contents/.gi/templates.yaml?ref={sha}")
    if file["encoding"] != "base64":
        raise ValueError("invalid qualification template encoding")
    templates = json.loads(base64.b64decode(file["content"]))["templates"]
    if any(template["key"] == QUEUED_PR_SPLIT_TEMPLATE for template in templates):
        for row in splits:
            row["queue_pr_split"] = True


DEPENDABOT_BOT_ID = "49699333"
DEPENDABOT_REF = re.compile(r"dependabot/(?:[A-Za-z0-9][A-Za-z0-9._-]*/)*[A-Za-z0-9][A-Za-z0-9._-]*")


def is_dependabot(pr):
    user = pr.get("user") or {}
    head = pr.get("head") or {}
    base = pr.get("base") or {}
    ref = head.get("ref")
    return (user.get("type") == "Bot" and user.get("login") == "dependabot[bot]"
            and str(user.get("id")) == DEPENDABOT_BOT_ID
            and base.get("ref") == "main"
            and isinstance(ref, str) and DEPENDABOT_REF.fullmatch(ref) is not None)


def admit_pr_author(pr):
    author = pr["user"]["login"]
    if pr["user"].get("type") == "Bot":
        match = re.fullmatch(r"([A-Za-z0-9-]+)\[bot\]", author)
        expected = os.environ.get("SKIPPY_UPGRADE_APP_BOT_ID", "")
        if (match and re.fullmatch(r"[1-9][0-9]*", expected)
                and str(pr["user"].get("id")) == expected
                and pr["base"]["ref"] == "main"
                and re.fullmatch(r"automation/llama-[a-f0-9]{12}", pr["head"]["ref"])):
            return
        if is_dependabot(pr):
            return
        raise ValueError("PR bot is not the configured upgrade publisher App or Dependabot")
    if not re.fullmatch(r"[A-Za-z0-9-]+", author):
        raise ValueError("invalid PR identity")
    permission = github(f"repos/{REPO}/collaborators/{author}/permission")["permission"]
    if permission not in {"admin", "write", "maintain"}:
        raise ValueError("PR author is not a trusted collaborator")


def admit_pr(sha):
    approved_fork = (os.environ.get("GITHUB_EVENT_NAME") == "workflow_run"
                     and os.environ.get("GITHUB_WORKFLOW_REF") ==
                     f"{REPO}/.github/workflows/fork-native.yml@refs/heads/main")
    if approved_fork:
        number = os.environ.get("APPROVED_FORK_PR", "")
        if not re.fullmatch(r"[1-9][0-9]*", number):
            raise ValueError("missing approved fork PR identity")
        current = github(f"repos/{REPO}/pulls/{number}")
    else:
        pulls = github(f"repos/{REPO}/commits/{sha}/pulls")
        current = next((pr for pr in pulls if pr["head"]["sha"] == sha and pr["state"] == "open"), None)
    if current is None or current["state"] != "open" or current["head"]["sha"] != sha:
        raise ValueError("no current open PR for tested SHA")
    fork = current["head"]["repo"]["full_name"] != REPO
    if fork and not approved_fork:
        raise ValueError("fork PR requires the protected approved-fork controller")
    number, author = current["number"], current["user"]["login"]
    if type(number) is not int or number <= 0:
        raise ValueError("invalid PR identity")
    if fork:
        if not re.fullmatch(r"[A-Za-z0-9-]+", author):
            raise ValueError("invalid PR identity")
    else:
        admit_pr_author(current)
    latest = github(f"repos/{REPO}/pulls/{number}")
    if latest.get("state") != "open" or latest["head"]["sha"] != sha:
        raise ValueError("PR head changed during inference admission")


def output(**values):
    with open(os.environ["GITHUB_OUTPUT"], "a", encoding="utf-8") as stream:
        for key, value in values.items():
            stream.write(f"{key}={value}\n")


def admit_release_candidate(sha):
    if (os.environ["GITHUB_EVENT_NAME"] not in {"workflow_dispatch", "schedule"}
            or os.environ["GITHUB_REF"] != "refs/heads/main"
            or os.environ["GITHUB_WORKFLOW_REF"] != f"{REPO}/.github/workflows/release.yml@refs/heads/main"):
        raise ValueError("release candidates require a protected Release dispatch or schedule")
    run = os.environ["GITHUB_RUN_ID"]
    if not re.fullmatch(r"[1-9][0-9]*", run):
        raise ValueError("invalid release run ID")
    ref = github(f"repos/{REPO}/git/ref/heads/release-candidates/{run}")
    commit = github(f"repos/{REPO}/git/commits/{sha}")
    if (ref["object"]["sha"] != sha
            or [parent["sha"] for parent in commit["parents"]] != [os.environ["GITHUB_SHA"]]
            or not commit["message"].rstrip().endswith(f"\n\nSkippy-Release-Run: {run}")):
        raise ValueError("inference candidate does not belong to this release run")


def admit():
    event = read_json(Path(os.environ["GITHUB_EVENT_PATH"]))
    name = os.environ["GITHUB_EVENT_NAME"]
    is_pr = name in {"workflow_run", "pull_request_target"}
    candidate = os.environ.get("RELEASE_CANDIDATE")
    if candidate:
        plan("release", candidate)
        admit_release_candidate(candidate)
        output(source=candidate, profile="release")
        return
    if name == "workflow_run":
        run = event["workflow_run"]
        if run["conclusion"] != "success":
            raise ValueError("upstream CI did not pass")
        sha = run["head_sha"]
    elif name == "pull_request_target":
        sha = event["pull_request"]["head"]["sha"]
    else:
        sha = os.environ["GITHUB_SHA"]
    profile = ("pr" if is_pr else "nightly" if name == "schedule"
               else os.environ.get("QUALIFICATION_PROFILE", "release"))
    plan(profile, sha)
    if is_pr:
        admit_pr(sha)
    output(source=sha, profile=profile)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    actions = parser.add_subparsers(dest="action", required=True)
    actions.add_parser("admit")
    for name in ("matrix", "plan"):
        action = actions.add_parser(name)
        action.add_argument("profile")
        action.add_argument("sha")
        if name == "plan":
            action.add_argument("output", type=Path)
        else:
            action.add_argument("--include-smoke", action="store_true")
            action.add_argument("--detect-queued-pr-split", action="store_true")
    args = parser.parse_args()
    if args.action == "admit":
        admit()
        return
    if args.action == "matrix":
        rows = matrix(args.profile, args.sha, args.include_smoke)
        if args.detect_queued_pr_split:
            detect_queued_pr_split(rows, args.sha)
        output(matrix=json.dumps({"include": rows}, separators=(",", ":")))
    else:
        result = plan(args.profile, args.sha)
        args.output.parent.mkdir(parents=True, exist_ok=True)
        write_json(args.output, result)
        print(f'Wrote {len(result["rows"])} planned configurations; no inference was executed')


if __name__ == "__main__":
    try:
        main()
    except (OSError, ValueError, TypeError, KeyError, subprocess.SubprocessError) as error:
        sys.exit(str(error))
