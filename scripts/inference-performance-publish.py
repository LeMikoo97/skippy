#!/usr/bin/env python3
"""Publish nightly controlled inference performance evidence and cards to Hugging Face."""

import argparse
from importlib.util import module_from_spec, spec_from_file_location
import os
from pathlib import Path
import re
import sys

from lib.ci_artifacts import read_json
from lib.inference_baselines import SHA
from lib.inference_markdown import run_summary, utc
from lib.performance_publish import nightly_performance_run

REPO = "meshllm/skippy-inference-qualification"
SOURCE_REPO = "Mesh-LLM/skippy"
PUBLISHER_SCRIPT = Path(__file__).resolve().with_name("inference-publish-nightly.py")


def _performance_publication_allowed(environment):
    expected = {
        "GITHUB_REPOSITORY": SOURCE_REPO,
        "GITHUB_REF": "refs/heads/main",
        "GITHUB_WORKFLOW_REF": f"{SOURCE_REPO}/.github/workflows/inference-performance-nightly.yml@refs/heads/main",
    }
    return (
        environment.get("GITHUB_EVENT_NAME") in {"schedule", "workflow_dispatch"}
        and all(environment.get(key) == value for key, value in expected.items())
        and bool(environment.get("GITHUB_SHA"))
        and environment.get("GITHUB_WORKFLOW_SHA") == environment.get("GITHUB_SHA")
    )


def _load_publisher():
    spec = spec_from_file_location("inference_publish_nightly", PUBLISHER_SCRIPT)
    module = module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def admit(environment):
    if not _performance_publication_allowed(environment):
        raise ValueError("only nightly performance on protected main can publish")
    source = environment["GITHUB_SHA"]
    if not SHA.fullmatch(source) or environment.get("CANDIDATE") != source:
        raise ValueError("nightly performance publication source must match the workflow SHA")
    run_id, attempt, number = (environment[key] for key in (
        "GITHUB_RUN_ID", "GITHUB_RUN_ATTEMPT", "GITHUB_RUN_NUMBER",
    ))
    if any(not re.fullmatch(r"[1-9][0-9]*", value) for value in (run_id, attempt, number)):
        raise ValueError("invalid nightly performance run identity")
    started_at = environment["RUN_STARTED_AT"]
    utc(started_at)
    result = environment["REPORT_RESULT"]
    if result not in {"success", "failure", "cancelled"}:
        raise ValueError("invalid nightly performance report result")
    return source, run_id, attempt, int(number), started_at, result == "success"


def publish(api, fetch_file, add, delete, evidence, identity, report_output=None, *, repo=REPO):
    publisher = _load_publisher()
    return publisher.publish(
        api, fetch_file, add, delete, evidence, identity, report_output=report_output,
        run_builder=nightly_performance_run, repo=repo,
        commit_prefix="Publish Skippy nightly inference performance",
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("evidence", type=Path)
    parser.add_argument("--dataset", default=REPO)
    args = parser.parse_args()
    args.evidence.mkdir(parents=True, exist_ok=True)
    identity = admit(os.environ)
    if not os.environ.get("HF_TOKEN"):
        raise ValueError("HF_TOKEN is required for nightly performance publication")
    from huggingface_hub import CommitOperationAdd, CommitOperationDelete, HfApi, hf_hub_download

    report_output = args.evidence / "publication-report.json"
    run = publish(HfApi(), hf_hub_download, CommitOperationAdd, CommitOperationDelete,
                  args.evidence, identity, report_output=report_output, repo=args.dataset)
    report = read_json(report_output)
    if os.environ.get("GITHUB_STEP_SUMMARY"):
        with Path(os.environ["GITHUB_STEP_SUMMARY"]).open("a", encoding="utf-8") as stream:
            stream.write(run_summary(report, run["id"]))
    return 0


if __name__ == "__main__":
    try:
        sys.exit(main())
    except (OSError, ValueError, KeyError, TypeError) as error:
        sys.exit(f"Nightly performance publication failed: {error}")
