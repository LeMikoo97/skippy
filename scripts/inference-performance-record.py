#!/usr/bin/env python3
"""Record a night's performance jobs and its verdict in MLflow.

Credentials come from MLFLOW_TRACKING_URI, MLFLOW_TRACKING_USERNAME and MLFLOW_TRACKING_PASSWORD,
and the experiment's name from MLFLOW_EXPERIMENT_NAME. This repository's logs are public, so
nothing this process writes names the server, the experiment or a run's address: the client's
own run links are switched off, and whatever it or this script writes is redacted on its way out.
"""

import argparse
import os
import re
import sys
import tempfile
import traceback
from pathlib import Path
from urllib.parse import urlsplit

from lib.ci_artifacts import read_json
from lib.performance_nightly import evidence, lanes
from lib.performance_record import Run, record_job, record_night, sha256

REQUIRED = ("MLFLOW_TRACKING_URI", "MLFLOW_TRACKING_USERNAME", "MLFLOW_TRACKING_PASSWORD",
            "MLFLOW_EXPERIMENT_NAME")
# MLflow takes at most 100 parameters or tags and 1,000 entries in one batch.
SMALL_BATCH, METRIC_BATCH = 100, 900
# The part of a run's or an experiment's address that survives when the server's name is withheld.
ADDRESS = re.compile(r"#/experiments/[^\s'\"]*")


def batches(items, size):
    return [items[index:index + size] for index in range(0, len(items), size)]


def where(params, tags, without):
    """An MLflow run filter: these parameters and tags, and none of the tags in `without`."""
    def quoted(value):
        if type(value) is not str or "'" in value:
            raise ValueError("a search value is text without a quote")
        return f"'{value}'"

    return " and ".join([*(f"params.{name} = {quoted(value)}" for name, value in params.items()),
                         *(f"tags.`{name}` = {quoted(value)}" for name, value in tags.items()),
                         *(f"tags.`{name}` != {quoted(value)}" for name, value in (without or {}).items())])


def client_settings():
    """What the MLflow client reads from the environment, set before the client is made."""
    # a server that does not answer fails the recording; it never hangs the job
    os.environ.setdefault("MLFLOW_HTTP_REQUEST_TIMEOUT", "60")
    os.environ.setdefault("MLFLOW_HTTP_REQUEST_MAX_RETRIES", "2")
    # the client prints the address of every run it ends, and this log is public
    os.environ["MLFLOW_SUPPRESS_PRINTING_URL_TO_STDOUT"] = "true"


class Experiment:
    """One MLflow experiment, as the calls the recorder makes."""

    def __init__(self):
        missing = [name for name in REQUIRED if not os.environ.get(name)]
        if missing:
            raise ValueError(f'not set: {", ".join(missing)}')
        client_settings()
        import mlflow
        from mlflow.entities import Metric, Param, RunTag
        from mlflow.tracking import MlflowClient
        self.artifacts, self.entities = mlflow.artifacts, (Metric, Param, RunTag)
        self.client = MlflowClient()
        found = self.client.get_experiment_by_name(os.environ["MLFLOW_EXPERIMENT_NAME"])
        if found is None:
            raise ValueError("the experiment does not exist, or this account cannot see it")
        self.experiment = found.experiment_id

    @staticmethod
    def run(found):
        return Run(found.info.run_id, found.info.status, dict(found.data.tags), dict(found.data.params),
                   dict(found.data.metrics))

    def find(self, key):
        runs = self.client.search_runs([self.experiment], filter_string=where({}, {"eval.key": key}, None),
                                       max_results=2)
        return self.run(runs[0]) if runs else None

    def get(self, run_id):
        return self.run(self.client.get_run(run_id))

    def search(self, params, tags, without=None):
        return [self.run(found) for found in self.client.search_runs(
            [self.experiment], filter_string=where(params, tags, without), max_results=500)]

    def create(self, name, tags):
        return self.client.create_run(self.experiment, run_name=name, tags=tags).info.run_id

    def log(self, run_id, metrics=(), params=None, tags=None):
        metric, param, tag = self.entities
        for chunk in batches([param(name, value) for name, value in (params or {}).items()], SMALL_BATCH):
            self.client.log_batch(run_id, params=chunk)
        for chunk in batches([tag(name, value) for name, value in (tags or {}).items()], SMALL_BATCH):
            self.client.log_batch(run_id, tags=chunk)
        for chunk in batches([metric(*entry) for entry in metrics], METRIC_BATCH):
            self.client.log_batch(run_id, metrics=chunk)

    def finish(self, run_id):
        self.client.set_terminated(run_id, "FINISHED")

    def attach(self, run_id, path):
        if path.is_dir():
            self.client.log_artifacts(run_id, str(path), artifact_path=path.name)
        else:
            self.client.log_artifact(run_id, str(path))

    def artifact_sha256(self, run_id, name):
        with tempfile.TemporaryDirectory() as scratch:
            return sha256(self.artifacts.download_artifacts(run_id=run_id, artifact_path=name, dst_path=scratch))

    def link(self, run_id):
        return f'{os.environ["MLFLOW_TRACKING_URI"].rstrip("/")}/#/experiments/{self.experiment}/runs/{run_id}'


def record(root):
    """Every lane's finished job, then the night. A job whose evidence checks held is recorded as
    verified; any other stays awaiting audit. A job already recorded is left as it is, so a
    rerun records only what is missing."""
    report = read_json(root / "nightly/nightly.json")
    log = (root / "nightly/nightly.md").read_text(encoding="utf-8")
    run = {"url": os.environ["RUN_URL"], "id": os.environ["GITHUB_RUN_ID"],
           "attempt": os.environ["GITHUB_RUN_ATTEMPT"]}
    found = evidence(root, lanes(), run["id"])
    tracking = Experiment()
    jobs = {}
    for lane in report["lanes"]:
        directory = found.get(lane["id"])
        label = (read_json(directory / "plan.json")["jobs"][0]["label"]
                 if directory is not None and lane["job"] is not None else None)
        if label is None or not (directory / f"{label}-rows.jsonl").is_file():
            print(f'{lane["id"]}: no finished job to record')
            continue
        standing = "unaudited" if lane["checks"] else "verified"
        ids = record_job(tracking, directory, label, lane["job"], standing,
                         extra={"eval.trigger": "nightly", "ci.run": run["url"]})
        jobs[lane["id"]] = ids["job"]
        print(f'{lane["id"]}: {lane["job"]} recorded as {standing}, {len(ids["arms"])} arms')
    record_night(tracking, report, log, [root / "nightly/nightly.json", root / "nightly/nightly.md"], run, jobs)
    print("the night is recorded")


def redacted(text):
    """`text` without the tracking server, its experiment, its account or a run's address, for a
    public log."""
    uri = os.environ.get("MLFLOW_TRACKING_URI", "")
    for private in (uri.rstrip("/"), urlsplit(uri).hostname, os.environ.get("MLFLOW_EXPERIMENT_NAME"),
                    os.environ.get("MLFLOW_TRACKING_USERNAME")):
        if private:
            text = text.replace(private, "[withheld]")
    return ADDRESS.sub("[withheld]", text)


class Public:
    """A stream of the public log. The client library writes to it as well as this script, a
    warning about a failed connection names the server, and a later client may print what this
    one does not: so everything written is redacted here, whoever writes it."""

    def __init__(self, stream):
        self.stream = stream

    def write(self, text):
        return self.stream.write(redacted(text))

    def __getattr__(self, name):
        return getattr(self.stream, name)


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("evidence", type=Path)
    record(parser.parse_args().evidence)


if __name__ == "__main__":
    sys.stdout, sys.stderr = Public(sys.stdout), Public(sys.stderr)
    try:
        main()
    except Exception as error:  # MLflow and its HTTP client raise types of their own
        sys.exit(redacted("".join(traceback.format_exception(error))))
