#!/usr/bin/env python3
"""Plan the nightly performance comparison of main, report where Skippy regressed and settle its result."""

import argparse
import json
import os
import subprocess
import sys
import traceback
from pathlib import Path

from lib.ci_artifacts import write_json
from lib.ci_process import command
from lib.performance_nightly import (WORKFLOW, compared, evidence, lane_report, lanes, markdown, matrix, night,
                                     previous, verdict)

REPO = "Mesh-LLM/skippy"
HOW = {"commits": "the commit the last successful nightly measured",
       "noise": "the same commit: an A/A run that measures the spread of two equal builds",
       "unchanged": "the same commit: main has not moved since the last successful nightly"}


def github(path):
    return json.loads(command(["gh", "api", path], overrides={"GH_TOKEN": os.environ["GH_TOKEN"]},
                              capture_stdout=True))


def plan():
    """Tonight's commit is the run's own head, so every lane and the next night's baseline agree on it."""
    candidate = os.environ["GITHUB_SHA"]
    if os.environ.get("GITHUB_REF") != "refs/heads/main":
        raise ValueError("the nightly measures main: run it from main")
    runs = github(f"repos/{REPO}/actions/workflows/{WORKFLOW}/runs?branch=main&status=success&per_page=20")
    found = previous(runs["workflow_runs"], int(os.environ["GITHUB_RUN_ID"]))
    baseline, mode = compared(candidate, found, os.environ.get("REBASELINE") == "true")
    lane_list = lanes()
    outputs = {"candidate": candidate, "baseline": baseline, "mode": mode,
               "matrix": json.dumps(matrix(lane_list), separators=(",", ":"))}
    with open(os.environ["GITHUB_OUTPUT"], "a", encoding="utf-8") as stream:
        stream.writelines(f"{name}={value}\n" for name, value in outputs.items())
    print(f"candidate {candidate}\nbaseline {baseline}: {HOW[mode]}")
    print(f'{len(lane_list)} lane(s): {", ".join(lane["id"] for lane in lane_list)}; nothing has run yet')


def summarized(text):
    if os.environ.get("GITHUB_STEP_SUMMARY"):
        with open(os.environ["GITHUB_STEP_SUMMARY"], "a", encoding="utf-8") as stream:
            stream.write(text)
    print(text, end="")


def report(root):
    """Check each lane's evidence and compare tonight's commit with the baseline, cell by cell.
    It writes the night's record and log under `root`/nightly and passes whatever it finds: the
    verdict job fails the night, so a regression is still kept with its evidence."""
    candidate, baseline, mode = (os.environ[name] for name in ("CANDIDATE", "BASELINE", "MODE"))
    if mode not in ("commits", "noise"):
        raise ValueError("a night that measured nothing has nothing to report")
    lane_list = lanes()
    found = evidence(root, lane_list, os.environ["GITHUB_RUN_ID"])
    result = night(candidate, baseline, mode,
                   [lane_report(lane, found.get(lane["id"]), candidate, baseline, mode) for lane in lane_list])
    output = root / "nightly"
    output.mkdir(parents=True, exist_ok=True)
    write_json(output / "nightly.json", result)
    text = markdown(result)
    (output / "nightly.md").write_text(text, encoding="utf-8")
    if os.environ.get("GITHUB_OUTPUT"):
        with open(os.environ["GITHUB_OUTPUT"], "a", encoding="utf-8") as stream:
            stream.writelines(f'{name}={result["totals"][name]}\n' for name in ("regressions", "unverified"))
    summarized(text)


def counts():
    """The report's counts as the workflow hands them on, or None when the report wrote none."""
    values = {name: os.environ.get(name.upper(), "") for name in ("regressions", "unverified")}
    return {name: int(value) for name, value in values.items()} if all(
        value.isdigit() for value in values.values()) else None


def settle():
    results = {name: os.environ.get(name.upper()) for name in ("plan", "measure", "report", "record", "publish")}
    passed, sentence = verdict(os.environ.get("MODE"), results, counts())
    summarized(sentence + "\n")
    if not passed:
        sys.exit(1)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    actions = parser.add_subparsers(dest="action", required=True)
    actions.add_parser("plan")
    actions.add_parser("report").add_argument("evidence", type=Path)
    actions.add_parser("verdict")
    args = parser.parse_args()
    if args.action == "plan":
        plan()
    elif args.action == "report":
        report(args.evidence)
    else:
        settle()


if __name__ == "__main__":
    try:
        main()
    except (OSError, ValueError, KeyError, TypeError, subprocess.SubprocessError) as error:
        traceback.print_exc()
        sys.exit(str(error))
