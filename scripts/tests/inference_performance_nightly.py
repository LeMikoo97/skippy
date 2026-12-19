"""Offline checks for the nightly performance comparison's lanes, baseline, evidence, regressions, verdict
and recording."""

import io
import json
import os
import unittest
from pathlib import Path
from runpy import run_path
from tempfile import TemporaryDirectory
from unittest.mock import patch

from lib import inference_noise_band, performance_nightly, performance_plan, performance_report
from lib.performance_arms import may_reject
from lib.performance_audit import audit
from lib.performance_nightly import (cells, compared, effective_tolerance, evidence, extract_nightly_history,
                                     lane_report, lanes, load_noise_config, markdown, matrix, memory_observation,
                                     night, parse_noise_config, previous, receipt_audit_summary, verdict)
from lib.performance_record import NOTE_LIMIT, Run, night_note, record_job, record_night, sha256

SCRIPT = str(Path(__file__).resolve().parents[1] / "inference-performance-nightly.py")
RECORDER = str(Path(__file__).resolve().parents[1] / "inference-performance-record.py")
MACHINE = "metal:Apple M3 Ultra"
CANDIDATE, BASELINE, PIN = "a" * 40, "b" * 40, "c" * 40
LANE = {"id": "metal-studio", "backend": "metal", "node": "n1", "model": "qwen35-4b", "servers": None,
        "trace": False, "rounds": 3}


def shipped():
    return performance_plan.read_json(performance_nightly.NIGHTLY)


def admitted(servers=None, trace=False, baseline_reference=None, baseline=BASELINE):
    """A plan as `admit` writes it, for one model on the node n1."""
    return {"arms": performance_plan.arms(CANDIDATE, baseline, PIN, baseline_reference), "models": ["qwen35-4b"],
            "rounds": 3, "trace": trace, "servers": servers, "jobs": [{"label": "n1"}]}


def measured(plan, rate=None):
    """A record in which every arm measured every point each round, as its plan admitted: `rate`
    gives an arm's output tokens a second, and llama-server rejects what its pool cannot hold."""
    shape = performance_plan.scenario(plan.get("servers"))
    points = [(server, point) for server in shape["servers"] for point in server["points"]]
    samples = []
    for index in range(plan["rounds"]):
        for arm in plan["arms"]:
            for server, point in points:
                rejected = ({"requests": point["requests"], "failed": point["requests"], "cut_short": 0, "errors": []}
                            if may_reject(arm, server, point) else None)
                metrics = {"output_tok_s": (rate or {}).get(arm["label"], 100.0) + index, "ttft_ms_p50": 50.0 + index,
                           "itl_ms_p50": 10.0 + index, "output_tokens_mean": point["output_tokens"]}
                samples.append({"model": plan["models"][0], "round": index + 1, "arm": arm["label"],
                                "server": server["id"], "point": point["id"], "applied": {}, "unsupported": [],
                                "metrics": dict.fromkeys(metrics) if rejected else metrics, "rejected": rejected})
    record = {"harness": "d" * 40, "scenario_sha256": "e" * 64, "started_at": "2026-11-30T12:00:00+00:00",
              "host": {"node": "n1", "chip": "Apple M3 Ultra", "backend": "metal"},
              "arms": [{**arm, "binary_sha256": "f" * 64} for arm in plan["arms"]],
              "models": {plan["models"][0]: {"revision": "r1", "trained_context": 262144}}, "samples": samples}
    if plan["trace"]:
        record["diagnostic"] = {"samples": [{"point": point["id"]} for _, point in points]}
    return record


def rounds(arm, values, metric="output_tok_s"):
    return [{"model": "m", "server": "s", "point": "p", "arm": arm, "metrics": {metric: value}, "rejected": None}
            for value in values]


class LaneTests(unittest.TestCase):
    def broken(self, change):
        value = shipped()
        change(value)
        with patch.object(performance_nightly, "read_json", return_value=value):
            with self.assertRaises(ValueError):
                lanes()

    def test_every_shipped_lane_plans_a_job_on_its_pinned_node(self):
        noise_config = load_noise_config()
        shipped_lanes = lanes()
        self.assertEqual([lane["id"] for lane in shipped_lanes],
                         ["metal-mini", "metal-m5-agentx", "metal-m3-studio", "metal-studio", "cuda-spark", "cuda-x86"])
        for baseline_ref in (None, "e" * 40):
            arm_list = performance_plan.arms(CANDIDATE, BASELINE, PIN, baseline_ref)
            for lane in shipped_lanes:
                spec = performance_plan.job_spec("d" * 40, arm_list, [lane["model"]], lane["rounds"], lane["node"],
                                                 lane["id"], trace=lane["trace"], backend=lane["backend"],
                                                 servers=lane["servers"])
                self.assertEqual(spec["target"]["nodes"], [lane["node"]])
                self.assertIn(lane["node"], noise_config["nodes"])
                shape = performance_plan.scenario(lane["servers"])
                steps = performance_plan.job_steps(arm_list, [lane["model"]], lane["rounds"], shape["servers"],
                                                   lane["trace"], lane["backend"])
                self.assertLessEqual(sum(minutes * 60 for _, _, minutes in steps), performance_plan.JOB_SECONDS,
                                     lane["id"])
        for hw in ("Apple M1 Ultra", "Apple M3 Ultra", "Apple M5 Pro", "NVIDIA GB10", "NVIDIA GeForce RTX 5080"):
            self.assertIn(hw, noise_config["hardware"])
        workflow_text = (performance_plan.ROOT / ".github/workflows/inference-performance.yml").read_text(encoding="utf-8")
        self.assertIn(
            "group: inference-performance-${{ inputs.backend }}-${{ inputs.candidate }}-${{ inputs.baseline }}-${{ inputs.nodes }}",
            workflow_text,
        )
        nightly_wf = (performance_plan.ROOT / ".github/workflows/inference-performance-nightly.yml").read_text(
            encoding="utf-8"
        )
        self.assertIn("GH_TOKEN: ${{ github.token }}", nightly_wf)

    def test_a_lane_is_one_pinned_model_on_a_node_of_its_own(self):
        def second(field, value):
            return lambda config: config["lanes"][1].update({field: value})

        first = shipped()["lanes"][0]
        for change in (second("id", first["id"]), second("node", first["node"]), second("id", "Metal Mini"),
                       second("backend", "space-heater"), second("model", "no-such-model"),
                       second("model", ["qwen35-4b", "qwen35-9b"]), second("node", "two nodes"),
                       second("servers", []), second("servers", ["no-such-server"]), second("servers", "lanes4"),
                       second("trace", "true"), second("rounds", 3),
                       lambda config: config["lanes"][0].pop("node"),
                       lambda config: config.update(rounds=performance_plan.MAX_ROUNDS + 1),
                       lambda config: config.update(rounds="3"),
                       lambda config: config.update(lanes=[]),
                       lambda config: config.update(schema_version=2)):
            self.broken(change)

    def test_a_lane_may_name_its_servers_and_a_trace_pass(self):
        value = shipped()
        value["lanes"][0].update(servers=["lanes4", "lanes4-pool32k"], trace=True)
        with patch.object(performance_nightly, "read_json", return_value=value):
            first = lanes()[0]
        self.assertEqual((first["servers"], first["trace"]), (["lanes4", "lanes4-pool32k"], True))
        row = matrix([first])["include"][0]
        self.assertEqual((row["servers"], row["trace"], row["rounds"]), ("lanes4,lanes4-pool32k", True, value["rounds"]))

    def test_the_matrix_gives_the_workflow_one_call_per_lane(self):
        shipped_lanes = shipped()["lanes"]
        rows = matrix(lanes())["include"]
        self.assertEqual([row["id"] for row in rows], [lane["id"] for lane in shipped_lanes])
        for row, lane in zip(rows, shipped_lanes):
            self.assertEqual(set(row), {"id", "backend", "node", "nodes", "node_pool", "hardware",
                                        "model", "servers", "trace", "rounds"})
            self.assertEqual((row["nodes"], row["node_pool"], row["servers"], row["trace"]),
                             (lane["node"], False, ",".join(lane.get("servers") or []), False))
        json.dumps(rows)


class BaselineTests(unittest.TestCase):
    def run_record(self, **overrides):
        return {"id": 7, "conclusion": "success", "head_branch": "main", "event": "schedule",
                "head_sha": BASELINE, **overrides}

    def test_the_baseline_is_the_last_successful_nightlys_commit_on_main(self):
        newer = self.run_record(id=9, head_sha=PIN)
        self.assertEqual(previous([newer, self.run_record()], 11), PIN)
        self.assertEqual(previous([newer, self.run_record()], 9), BASELINE)
        self.assertEqual(previous([self.run_record(event="workflow_dispatch")], 11), BASELINE)
        for skipped in ({"conclusion": "failure"}, {"conclusion": None}, {"head_branch": "feature"},
                        {"event": "pull_request"}, {"head_sha": "abc"}, {"head_sha": None}):
            self.assertIsNone(previous([self.run_record(**skipped)], 11))
        self.assertIsNone(previous([], 11))

    def test_a_night_compares_commits_or_measures_noise_or_measures_nothing(self):
        self.assertEqual(compared(CANDIDATE, BASELINE, False), (BASELINE, "commits"))
        self.assertEqual(compared(CANDIDATE, CANDIDATE, False), (CANDIDATE, "unchanged"))
        self.assertEqual(compared(CANDIDATE, None, False), (CANDIDATE, "noise"))
        for found in (BASELINE, CANDIDATE, None):
            self.assertEqual(compared(CANDIDATE, found, True), (CANDIDATE, "noise"))
        with self.assertRaises(ValueError):
            compared("main", BASELINE, False)

    def test_plan_hands_the_workflow_its_commits_and_lanes(self):
        plan = run_path(SCRIPT)["plan"]
        asked = []

        def github(path):
            asked.append(path)
            return {"workflow_runs": [self.run_record()]}

        with TemporaryDirectory() as directory:
            output = Path(directory) / "output"
            environment = {"GITHUB_SHA": CANDIDATE, "GITHUB_REF": "refs/heads/main", "GITHUB_RUN_ID": "11",
                           "GITHUB_OUTPUT": str(output)}
            with patch.dict(plan.__globals__, github=github), patch.dict("os.environ", environment):
                plan()
                written = dict(line.split("=", 1) for line in output.read_text(encoding="utf-8").splitlines())
                with patch.dict("os.environ", GITHUB_REF="refs/heads/feature"):
                    with self.assertRaisesRegex(ValueError, "main"):
                        plan()
        self.assertEqual(asked[0], "repos/Mesh-LLM/skippy/actions/workflows/inference-performance-nightly.yml/runs"
                                   "?branch=main&status=success&per_page=20")
        self.assertEqual((written["candidate"], written["baseline"], written["mode"]),
                         (CANDIDATE, BASELINE, "commits"))
        self.assertEqual(json.loads(written["matrix"]), matrix(lanes()))


class AuditTests(unittest.TestCase):
    def test_a_job_that_measured_what_its_plan_admitted_holds(self):
        for plan in (admitted(), admitted(trace=True), admitted(servers=["lanes4", "lanes4-pool32k"]),
                     admitted(baseline_reference="d" * 40)):
            self.assertEqual(audit(plan, measured(plan), "n1"), [])

    def test_each_fault_is_named_once_however_many_rounds_repeat_it(self):
        def faults(change, node="n1", plan=admitted()):
            record = measured(plan)
            change(record)
            return audit(plan, record, node)

        def every(record, arm, point):
            return [sample for sample in record["samples"] if (sample["arm"], sample["point"]) == (arm, point)]

        def lacking(record):
            for sample in every(record, "baseline", "c4-short"):
                sample["unsupported"] = ["--kv-pool-tokens"]

        def short(record):
            for sample in every(record, "candidate", "c4-long-output"):
                sample["metrics"]["output_tokens_mean"] = 1900.5

        def unreported(record):
            every(record, "candidate", "c16-depth0")[0]["metrics"]["itl_ms_p50"] = None

        def refused(arm, point):
            def change(record):
                every(record, arm, point)[0]["rejected"] = {"requests": 8, "failed": 8, "cut_short": 0, "errors": []}
            return change

        self.assertEqual(faults(lambda record: None, node="n2"), ["it ran on n1, not the pinned n2"])
        self.assertEqual(faults(lambda record: record["samples"].pop()),
                         ["62 measured samples, not the 63 its arms, points and rounds make"])
        self.assertEqual(faults(lacking), ["baseline ran without --kv-pool-tokens"])
        self.assertEqual(faults(short),
                         ["candidate at c4-long-output wrote 1900.5 tokens a request, not the 2048 asked for"])
        self.assertEqual(faults(unreported), ["candidate at c16-depth0 is missing a metric"])
        self.assertEqual(faults(refused("candidate", "c16-depth4096")),
                         ["candidate at c16-depth4096 failed requests its pool could hold"])
        self.assertEqual(faults(refused("reference", "single-short")),
                         ["reference at single-short failed requests its pool could hold"])
        self.assertEqual(faults(lambda record: every(record, "candidate", "c4-short")[0].update(point="elsewhere")),
                         ["candidate at elsewhere is not a cell of the plan"])
        self.assertEqual(faults(lambda record: record.pop("diagnostic"), plan=admitted(trace=True)),
                         ["0 traced samples, not one for each of its 7 points"])


class RegressionTests(unittest.TestCase):
    slower = rounds("baseline", (100, 101, 99)) + rounds("candidate", (90, 91, 89))

    def only(self, samples, mode="commits"):
        found, = cells({"samples": samples}, mode)
        return found

    def test_a_cell_moves_only_past_the_tolerance_with_its_rounds_apart(self):
        slower = self.only(self.slower)
        self.assertEqual((slower["state"], slower["owner"]), ("regressed", "skippy"))
        self.assertAlmostEqual(slower["percent"], -10.0)
        faster = self.only(rounds("baseline", (100, 101, 99)) + rounds("candidate", (110, 111, 109)))
        self.assertEqual((faster["state"], faster["owner"]), ("improved", None))
        later = self.only(rounds("baseline", (100, 101, 99), "ttft_ms_p50")
                          + rounds("candidate", (110, 111, 109), "ttft_ms_p50"))
        self.assertEqual((later["state"], later["owner"]), ("regressed", "skippy"))
        level = self.only(rounds("baseline", (100, 101, 99)) + rounds("candidate", (100.5, 101.5, 99.5)))
        self.assertEqual(level["state"], "within")
        mixed = self.only(rounds("baseline", (90, 100, 110)) + rounds("candidate", (88, 95, 109)))
        self.assertEqual((mixed["state"], mixed["owner"]), ("uncertain", None))

    def test_two_arms_of_one_commit_measure_noise_and_never_a_regression(self):
        found = self.only(self.slower, "noise")
        self.assertEqual((found["state"], found["owner"]), ("noise", None))

    def test_a_regression_is_llama_cpps_when_the_pin_moved_and_llama_server_lost_as_much(self):
        old_pin = rounds("baseline-reference", (200, 201, 199))
        inherited = self.only(self.slower + old_pin + rounds("reference", (180, 181, 179)))
        self.assertEqual((inherited["state"], inherited["owner"]), ("regressed", "llama.cpp"))
        self.assertAlmostEqual(inherited["llama_percent"], -10.0)
        mostly_ours = self.only(self.slower + old_pin + rounds("reference", (194, 195, 193)))
        self.assertEqual(mostly_ours["owner"], "skippy")
        same_pin = self.only(self.slower + rounds("reference", (180, 181, 179)))
        self.assertEqual((same_pin["owner"], same_pin["llama_percent"]), ("skippy", None))

    def test_a_cell_an_arm_did_not_measure_and_a_metric_outside_the_headline_are_left_out(self):
        self.assertEqual(cells({"samples": rounds("candidate", (90, 91, 89))}, "commits"), [])
        rejected = [{**sample, "metrics": {"output_tok_s": None}, "rejected": {"requests": 8}}
                    for sample in rounds("baseline", (100, 101, 99))]
        self.assertEqual(cells({"samples": rejected + rounds("candidate", (90, 91, 89))}, "commits"), [])
        self.assertEqual(cells({"samples": rounds("baseline", (9, 9, 9), "request_per_s")
                                + rounds("candidate", (1, 1, 1), "request_per_s")}, "commits"), [])


class NightTests(unittest.TestCase):
    def write(self, directory, plan, record=None):
        directory.mkdir(parents=True)
        (directory / "plan.json").write_text(json.dumps(plan), encoding="utf-8")
        (directory / "jobs.json").write_text(json.dumps(["job_1"]), encoding="utf-8")
        if record is not None:
            (directory / "n1-performance.json").write_text(json.dumps(record), encoding="utf-8")

    def test_each_lane_reads_the_newest_attempt_that_uploaded_its_evidence(self):
        with TemporaryDirectory() as directory:
            root = Path(directory)
            for name in ("inference-performance-metal-studio-77-1", "inference-performance-metal-studio-77-2",
                         "inference-performance-metal-studio-78-9", "inference-performance-metal-77-3",
                         "nightly-inference-performance-77-1"):
                (root / name).mkdir()
            found = evidence(root, [LANE, {**LANE, "id": "cuda-spark"}], "77")
            self.assertEqual({lane: path.name for lane, path in found.items()},
                             {"metal-studio": "inference-performance-metal-studio-77-2"})
            self.assertEqual(evidence(root / "missing", [LANE], "77"), {})

    def test_a_night_counts_skippys_regressions_and_names_the_lanes_that_did_not_hold(self):
        plan = admitted()
        with TemporaryDirectory() as directory:
            root = Path(directory)
            absent = lane_report(LANE, None, CANDIDATE, BASELINE, "commits")
            self.assertEqual((absent["checks"], absent["cells"]),
                             (["its job was not planned, or its evidence was not uploaded"], []))
            self.write(root / "unfinished", plan)
            unfinished = lane_report({**LANE, "id": "cuda-spark"}, root / "unfinished", CANDIDATE, BASELINE, "commits")
            self.assertEqual((unfinished["job"], unfinished["cells"]), ("job_1", []))
            self.assertIn("did not finish", unfinished["checks"][0])
            self.write(root / "held", plan, measured(plan, rate={"candidate": 70.0}))
            held = lane_report(LANE, root / "held", CANDIDATE, BASELINE, "commits")
            other = lane_report(LANE, root / "held", "e" * 40, BASELINE, "commits")
            quiet = lane_report(LANE, root / "held", CANDIDATE, BASELINE, "noise")
        self.assertEqual((held["checks"], held["host"], held["ran_on"], held["job"]),
                         ([], "Apple M3 Ultra", "n1", "job_1"))
        # seven points, each with throughput, time to first token and time between tokens
        self.assertEqual(len(held["cells"]), 21)
        self.assertEqual({found["state"] for found in held["cells"] if found["metric"] == "output_tok_s"},
                         {"regressed"})
        self.assertEqual({found["state"] for found in held["cells"] if found["metric"] != "output_tok_s"}, {"within"})
        self.assertEqual(other["checks"], ["its plan is not tonight's commits and this lane's model"])

        report = night(CANDIDATE, BASELINE, "commits", [held, unfinished])
        self.assertEqual(report["totals"], {"lanes": 2, "unverified": 1, "cells": 21, "regressions": 7,
                                            "llama_regressions": 0, "improvements": 0, "uncertain": 0})
        json.dumps(report)
        text = markdown(report)
        for expected in ("**7 regressions in Skippy**", "## Regressions",
                         "| metal-studio | Apple M3 Ultra | qwen35-4b | c16-depth0 | Output throughput |",
                         "Regressed; round ranges do not overlap", "| Skippy |", "## Evidence", "| held |",
                         "did not finish"):
            self.assertIn(expected, text)
        for absent_text in ("http", "## Improvements", "## Spread"):
            self.assertNotIn(absent_text, text)

        noise = night(CANDIDATE, CANDIDATE, "noise", [quiet])
        self.assertEqual((noise["totals"]["regressions"], noise["totals"]["cells"]), (0, 21))
        text = markdown(noise)
        for expected in ("an A/A run", "## Spread of two equal builds", "-29.70%"):
            self.assertIn(expected, text)
        self.assertNotIn("## Regressions", text)

    def test_report_writes_the_nights_record_log_and_counts(self):
        report = run_path(SCRIPT)["report"]
        plan = admitted()
        with TemporaryDirectory() as directory:
            root, output = Path(directory) / "evidence", Path(directory) / "output"
            self.write(root / "inference-performance-metal-studio-11-1", plan,
                       measured(plan, rate={"candidate": 70.0}))
            environment = {"CANDIDATE": CANDIDATE, "BASELINE": BASELINE, "MODE": "commits", "GITHUB_RUN_ID": "11",
                           "GITHUB_OUTPUT": str(output), "GITHUB_STEP_SUMMARY": "", "GH_TOKEN": ""}
            with patch.dict(report.__globals__, lanes=lambda: [LANE]), patch.dict("os.environ", environment):
                report(root)
                with patch.dict("os.environ", MODE="unchanged"):
                    with self.assertRaises(ValueError):
                        report(root)
            written = json.loads((root / "nightly/nightly.json").read_text(encoding="utf-8"))
            log = (root / "nightly/nightly.md").read_text(encoding="utf-8")
            counts = output.read_text(encoding="utf-8").splitlines()
        self.assertEqual((written["candidate"], written["baseline"], written["mode"]), (CANDIDATE, BASELINE, "commits"))
        self.assertEqual(written["totals"]["regressions"], 7)
        self.assertIn("## Regressions", log)
        self.assertEqual(counts, ["regressions=7", "unverified=0"])

    def test_report_wires_prior_history_for_confirmation_and_graceful_fallback(self):
        import io
        import zipfile
        mod = run_path(SCRIPT)
        report_fn = mod["report"]
        plan = admitted(servers=["lanes1"])

        def make_zip(payload):
            buf = io.BytesIO()
            with zipfile.ZipFile(buf, "w") as zf:
                zf.writestr("nightly.json", json.dumps(payload))
            return buf.getvalue()

        with TemporaryDirectory() as directory:
            root, output = Path(directory) / "evidence", Path(directory) / "output"
            self.write(root / "inference-performance-metal-studio-11-1", plan,
                       measured(plan, rate={"candidate": 70.0}))
            env = {"CANDIDATE": CANDIDATE, "BASELINE": BASELINE, "MODE": "commits", "GITHUB_RUN_ID": "11",
                   "GITHUB_OUTPUT": str(output), "GITHUB_STEP_SUMMARY": "", "GH_TOKEN": "tok"}
            # First night with empty prior artifact list -> unconfirmed (0 gating regressions).
            with patch.dict(report_fn.__globals__, lanes=lambda: [LANE],
                            github=lambda path: {"artifacts": []}), patch.dict("os.environ", env):
                report_fn(root)
            first = json.loads((root / "nightly/nightly.json").read_text(encoding="utf-8"))
            self.assertEqual(first["totals"]["regressions"], 0)
            self.assertIn("## Unconfirmed regressions", (root / "nightly/nightly.md").read_text(encoding="utf-8"))

            # Second night with first night's artifact -> confirmed regression.
            artifacts = {"artifacts": [
                {"id": 100, "name": "nightly-inference-performance-11-1", "expired": False},
                {"id": 99, "name": "nightly-inference-performance-10-2", "expired": False},
                {"id": 98, "name": "nightly-inference-performance-10-1", "expired": False},
            ]}
            downloaded = []

            def fake_bytes(path):
                downloaded.append(path)
                return make_zip(first)

            with patch.dict(report_fn.__globals__, lanes=lambda: [LANE],
                            github=lambda path: artifacts, github_bytes=fake_bytes), patch.dict("os.environ", env):
                report_fn(root)
            self.assertEqual(downloaded, ["repos/Mesh-LLM/skippy/actions/artifacts/99/zip"])
            second = json.loads((root / "nightly/nightly.json").read_text(encoding="utf-8"))
            self.assertEqual(second["totals"]["regressions"], 1)

            # Oversized uncompressed nightly.json entry inside a tiny zip is rejected cleanly.
            oversized_buf = io.BytesIO()
            with zipfile.ZipFile(oversized_buf, "w", compression=zipfile.ZIP_DEFLATED) as zf:
                zf.writestr("nightly.json", b" " * (mod["MAX_NIGHTLY_JSON_BYTES"] + 64))
            with patch.dict(report_fn.__globals__, lanes=lambda: [LANE],
                            github=lambda path: artifacts,
                            github_bytes=lambda path: oversized_buf.getvalue()), patch.dict("os.environ", env):
                report_fn(root)
            skipped = json.loads((root / "nightly/nightly.json").read_text(encoding="utf-8"))
            self.assertEqual(skipped["totals"]["regressions"], 0)


class NoiseFloorTests(unittest.TestCase):
    def sample_noise_config(self, **overrides):
        base = {
            "schema_version": 1,
            "unit": "percent",
            "source": "test-source",
            "notes": "test-notes",
            "exact": [{"node": "macmini-g2hg9f", "model": "qwen35-9b", "point": "single-short",
                       "metric": "output_tok_s", "tolerance_pct": 14.5}],
            "nodes": {"macmini-g2hg9f": {"backend": "metal", "hardware": "Apple M5 Pro",
                                         "metrics": {"output_tok_s": 10.8, "ttft_ms_p50": 31.26}}},
            "hardware": {"Apple M5 Pro": {"backend": "metal", "metrics": {"output_tok_s": 10.8, "ttft_ms_p50": 31.26}},
                         "Apple M3 Ultra": {"backend": "metal", "metrics": {"output_tok_s": 21.09}}},
            "backends": {"metal": {"metrics": {"output_tok_s": 8.0, "itl_ms_p50": 0.5}}},
        }
        base.update(overrides)
        return parse_noise_config(base)

    def test_precedence_exact_node_hardware_backend_global_and_dynamic_band(self):
        cfg = self.sample_noise_config()
        tol, src = effective_tolerance(cfg, "macmini-g2hg9f", "metal", "qwen35-9b", "single-short",
                                       "output_tok_s", hardware="Apple M5 Pro")
        self.assertEqual(float(tol * 100), 14.5)
        self.assertTrue(src.startswith("exact:"))

        tol, src = effective_tolerance(cfg, "macmini-g2hg9f", "metal", "qwen35-9b", "c4-short",
                                       "output_tok_s", hardware="Apple M5 Pro")
        self.assertEqual(float(tol * 100), 10.8)
        self.assertTrue(src.startswith("node:"))

        # Unseen hostname of a known hardware class inherits hardware tier floor.
        tol, src = effective_tolerance(cfg, "macstudio-new999", "metal", "qwen36-35b-a3b", "c4-short",
                                       "output_tok_s", hardware="Apple M3 Ultra")
        self.assertEqual(float(tol * 100), 21.09)
        self.assertEqual(src, "hardware:Apple M3 Ultra:output_tok_s")

        # Unknown node and unknown hardware fall back to backend, then global TOLERANCE.
        tol, src = effective_tolerance(cfg, "unknown-mac", "metal", "qwen35-9b", "c4-short",
                                       "output_tok_s", hardware="Apple M9")
        self.assertEqual(float(tol * 100), 8.0)
        self.assertEqual(src, "backend:metal:output_tok_s")

        tol, src = effective_tolerance(cfg, "unknown-mac", "metal", "qwen35-9b", "c4-short",
                                       "itl_ms_p50", hardware="Apple M9")
        self.assertEqual(tol, performance_report.TOLERANCE)
        self.assertIn("global:TOLERANCE", src)

        # Dynamic noise band widens when spread exceeds calibrated floor.
        tol, src = effective_tolerance(cfg, "macmini-g2hg9f", "metal", "qwen35-9b", "c4-short",
                                       "output_tok_s", series_changes=[0.08, -0.09, 0.08, -0.09],
                                       hardware="Apple M5 Pro")
        self.assertGreater(float(tol * 100), 30.0)
        self.assertTrue(src.startswith("noise_band:"))

    def test_extract_nightly_history_isolates_same_host_changes_and_confirms_cross_host(self):
        def make_night(ran_on, cand_val, state="within", owner=None):
            return {
                "schema_version": 1,
                "lanes": [{
                    "id": "metal-mini", "node": "macmini-g2hg9f", "ran_on": ran_on, "checks": [],
                    "cells": [{
                        "model": "qwen35-9b", "server": "lanes4", "point": "c4-short",
                        "metric": "output_tok_s", "state": state, "owner": owner,
                        "arms": {"candidate": {"median": cand_val}},
                    }],
                }],
            }

        # Chronological: Host A (100), Host B (200), Host A (102), Host B (204) -> newest first:
        prior = [
            make_night("macmini-hk732f", 204.0, state="unconfirmed", owner="skippy"),
            make_night("macmini-g2hg9f", 102.0),
            make_night("macmini-hk732f", 200.0),
            make_night("macmini-g2hg9f", 100.0),
        ]
        series_changes, prev_regs = extract_nightly_history(prior)
        key_a = ("metal-mini", "macmini-g2hg9f", "qwen35-9b", "lanes4", "c4-short", "output_tok_s")
        key_b = ("metal-mini", "macmini-hk732f", "qwen35-9b", "lanes4", "c4-short", "output_tok_s")
        # Each host only sees its own +2% change, NEVER the 100 -> 200 cross-host jump!
        self.assertEqual(series_changes[key_a], [performance_nightly.Decimal("0.02")])
        self.assertEqual(series_changes[key_b], [performance_nightly.Decimal("0.02")])
        # Previous regression key is machine-invariant so Host A tonight confirms Host B last night.
        self.assertEqual(prev_regs, {("metal-mini", "qwen35-9b", "lanes4", "c4-short", "output_tok_s")})

    def test_calibrated_blame_and_consecutive_night_confirmation(self):
        cfg = self.sample_noise_config()
        skippy_samples = [
            {"model": "qwen35-9b", "server": "lanes4", "point": "c4-short", "arm": arm,
             "metrics": {"output_tok_s": val}, "rejected": None}
            for arm, val in (("baseline", 100.0), ("candidate", 75.0))
        ]
        unconf, = cells({"host": {"node": "macmini-g2hg9f", "backend": "metal", "chip": "Apple M5 Pro"},
                         "samples": skippy_samples}, "commits", noise_config=cfg, previous_regressions=set(),
                        lane_id="metal-mini", node="macmini-g2hg9f", hardware="Apple M5 Pro", backend="metal")
        self.assertEqual((unconf["state"], unconf["owner"], unconf["confirmed"]), ("unconfirmed", "skippy", False))

        conf, = cells({"host": {"node": "macmini-hk732f", "backend": "metal", "chip": "Apple M5 Pro"},
                       "samples": skippy_samples}, "commits", noise_config=cfg,
                      previous_regressions={("metal-mini", "qwen35-9b", "lanes4", "c4-short", "output_tok_s")},
                      lane_id="metal-mini", node="macmini-hk732f", hardware="Apple M5 Pro", backend="metal")
        self.assertEqual((conf["state"], conf["owner"], conf["confirmed"]), ("regressed", "skippy", True))

        within_samples = [
            {"model": "qwen35-9b", "server": "lanes4", "point": "c4-short", "arm": arm,
             "metrics": {"output_tok_s": val}, "rejected": None}
            for arm, val in (("baseline", 100.0), ("candidate", 92.0))
        ]
        absorbed, = cells({"host": {"node": "macmini-g2hg9f", "backend": "metal", "chip": "Apple M5 Pro"},
                           "samples": within_samples}, "commits", noise_config=cfg,
                          node="macmini-g2hg9f", hardware="Apple M5 Pro", backend="metal")
        self.assertEqual(absorbed["state"], "within")


class ObservationTests(unittest.TestCase):
    def test_memory_observation_and_receipt_audit_are_non_gating(self):
        mib = 1024 ** 2
        plan = admitted(servers=["lanes1"])
        record = measured(plan, rate={"candidate": 100.0, "baseline": 100.0})
        for sample in record["samples"]:
            if sample["arm"] == "candidate":
                sample["memory"] = {"compute_bytes": 600 * mib, "process": {"peak_footprint_bytes": 4500 * mib}}
                sample["receipt_audit"] = {"outcome": "AUDIT FAIL", "overhead_pct": 4.2}
            elif sample["arm"] == "baseline":
                sample["memory"] = {"compute_bytes": 400 * mib, "process": {"peak_rss_bytes": 3000 * mib}}
                sample["receipt_audit"] = {"outcome": "AUDIT PASS", "overhead_pct": 2.0}
        record["samples"].append({
            "model": "qwen35-4b", "server": "lanes1", "point": "single-short", "arm": "candidate",
            "diagnostic": True, "metrics": {"output_tok_s": 50.0}, "rejected": None,
            "memory": {"compute_bytes": 9999 * mib, "process": {"peak_footprint_bytes": 9999 * mib}},
            "receipt_audit": {"outcome": "NO ANSWER", "overhead_pct": 99.0},
        })
        record["receipt_audit"] = {"no_audit": 2, "no_answer": 1, "overhead_pct": 3.1}

        mem = memory_observation(record)
        self.assertEqual(len(mem), 1)
        self.assertEqual(mem[0]["compute_bytes"],
                         {"candidate": float(600 * mib), "baseline": float(400 * mib), "delta_pct": 50.0})
        self.assertEqual(receipt_audit_summary(record),
                         {"audit_pass": 3, "audit_fail": 3, "no_audit": 2, "no_answer": 1, "overhead_pct": 3.1})

        clean_record = {**record, "samples": [s for s in record["samples"] if not s.get("diagnostic")]}
        with TemporaryDirectory() as tmp:
            root = Path(tmp)
            (root / "plan.json").write_text(json.dumps(plan), encoding="utf-8")
            (root / "jobs.json").write_text(json.dumps(["job_1"]), encoding="utf-8")
            (root / "n1-performance.json").write_text(json.dumps(clean_record), encoding="utf-8")
            lane = lane_report(LANE, root, CANDIDATE, BASELINE, "commits")
        report = night(CANDIDATE, BASELINE, "commits", [lane])
        self.assertEqual((report["totals"]["regressions"], report["totals"]["unverified"]), (0, 0))
        passed, _ = verdict("commits", {"plan": "success", "measure": "success", "report": "success",
                                          "record": "success", "publish": "success"}, report["totals"])
        self.assertTrue(passed)
        text = markdown(report)
        self.assertIn("## Memory footprint (Observation only — non-gating)", text)
        self.assertIn("## C4 verifiable receipts (Observation only — non-gating)", text)


class Memory:
    """An experiment in memory, as the calls the recorder makes."""

    def __init__(self):
        self.runs, self.files = {}, {}

    def run(self, run_id):
        held = self.runs[run_id]
        return Run(run_id, held["status"], dict(held["tags"]), dict(held["params"]), dict(held["metrics"]))

    def find(self, key):
        return next((self.run(run_id) for run_id, held in self.runs.items() if held["tags"].get("eval.key") == key),
                    None)

    def get(self, run_id):
        return self.run(run_id)

    def search(self, params, tags, without=None):
        return [self.run(run_id) for run_id, held in self.runs.items()
                if all(held["params"].get(name) == value for name, value in params.items())
                and all(held["tags"].get(name) == value for name, value in tags.items())
                and all(held["tags"].get(name) != value for name, value in (without or {}).items())]

    def create(self, name, tags):
        run_id = f"run{len(self.runs) + 1}"
        self.runs[run_id] = {"name": name, "status": "RUNNING", "tags": dict(tags), "params": {}, "metrics": {}}
        return run_id

    def log(self, run_id, metrics=(), params=None, tags=None):
        held = self.runs[run_id]
        held["params"].update(params or {})
        held["tags"].update(tags or {})
        held["metrics"].update({key: value for key, value, _, _ in metrics})

    def finish(self, run_id):
        self.runs[run_id]["status"] = "FINISHED"

    def attach(self, run_id, path):
        self.files[(run_id, path.name)] = sha256(path) if path.is_file() else "a directory"

    def artifact_sha256(self, run_id, name):
        return self.files[(run_id, name)]

    def link(self, run_id):
        return f"link:{run_id}"

    def keyed(self):
        """Every run by the key it was recorded under."""
        return {held["tags"]["eval.key"]: held for held in self.runs.values()}


def write_job(directory, plan, record, pull_requests=None, branches=None):
    """A job's evidence as the controller collects it, under the label n1 and the id job_1."""
    committed = {arm["sha"]: "2026-11-30T10:00:00Z" for arm in plan["arms"]}
    rows = performance_report.rows(record, performance_plan.scenario(plan.get("servers")), committed, "job_1",
                                   pull_requests or {}, branches)
    (directory / "n1-rows.jsonl").write_text("".join(json.dumps(row, sort_keys=True) + "\n" for row in rows),
                                             encoding="utf-8")
    (directory / "n1-performance.json").write_text(json.dumps(record), encoding="utf-8")
    (directory / "plan.json").write_text(json.dumps(plan), encoding="utf-8")
    (directory / "n1-logs").mkdir()
    (directory / "n1-logs/build-candidate.log").write_text("built\n", encoding="utf-8")


class RecordTests(unittest.TestCase):
    rate = {"candidate": 80.0, "baseline": 100.0, "reference": 160.0, "baseline-reference": 200.0}
    cell = "output_tok_s/c4-short"
    beside_llama = "output_tok_s_vs_llama/c4-short"

    def recorded(self, plan, standing="verified", **arms):
        """The experiment after one job is recorded twice, its runs by key, and the ids it returned."""
        tracking = Memory()
        with TemporaryDirectory() as directory:
            write_job(Path(directory), plan, measured(plan, rate=self.rate), **arms)
            ids = record_job(tracking, Path(directory), "n1", "job_1", standing, extra={"eval.trigger": "nightly"})
            count = len(tracking.runs)
            self.assertEqual(record_job(tracking, Path(directory), "n1", "job_1", standing), ids)
        self.assertEqual(len(tracking.runs), count)
        return tracking, tracking.keyed(), ids

    def test_a_nights_job_records_tonights_commit_as_main_and_the_last_nights_as_its_baseline(self):
        tracking, runs, ids = self.recorded(admitted())
        labels = ("candidate", "baseline", "reference")
        arm = {label: runs[f"job:job_1:{label}"] for label in labels}
        self.assertEqual(sorted(runs), sorted(
            ["job:job_1", f"trend:{MACHINE}:qwen35-4b:main", f"trend:{MACHINE}:qwen35-4b:reference"]
            + [f"job:job_1:{label}{part}" for label in labels for part in ("", ":detail")]))
        self.assertEqual([arm[label]["tags"]["arm.role"] for label in labels], ["main", "baseline", "reference"])
        self.assertEqual([arm[label]["name"] for label in labels],
                         ["Skippy main · qwen35-4b · " + "a" * 12, "Skippy main (baseline) · qwen35-4b · " + "b" * 12,
                          "llama-server · qwen35-4b · " + "c" * 12])
        self.assertEqual([arm[label]["tags"].get("view.current") for label in labels], ["true", None, "true"])
        self.assertEqual({held["status"] for held in runs.values()}, {"FINISHED"})
        self.assertEqual(ids, {"job": tracking.find("job:job_1").run_id,
                               "arms": {label: tracking.find(f"job:job_1:{label}").run_id for label in labels}})

        self.assertEqual((arm["candidate"]["metrics"][self.cell], arm["reference"]["metrics"][self.cell]), (81.0, 161.0))
        self.assertAlmostEqual(arm["candidate"]["metrics"][self.beside_llama], 81 / 161)
        self.assertAlmostEqual(arm["baseline"]["metrics"][self.beside_llama], 101 / 161)
        self.assertNotIn(self.beside_llama, arm["reference"]["metrics"])
        # llama-server rejects this point, so it has no figure there and Skippy none beside it
        self.assertEqual(arm["candidate"]["metrics"]["output_tok_s/c16-depth4096"], 81.0)
        self.assertNotIn("output_tok_s/c16-depth4096", arm["reference"]["metrics"])
        self.assertNotIn("output_tok_s_vs_llama/c16-depth4096", arm["candidate"]["metrics"])
        self.assertEqual(runs["job:job_1:candidate:detail"]["tags"]["mlflow.parentRunId"], ids["arms"]["candidate"])
        self.assertEqual(runs["job:job_1:candidate:detail"]["metrics"]["detail/lanes4/c4-short/output_tok_s/max"], 82.0)

        trend = runs[f"trend:{MACHINE}:qwen35-4b:main"]
        self.assertEqual((trend["name"], trend["tags"]["trend.job.job_1"], trend["metrics"][self.cell]),
                         (f"trend · Skippy main · qwen35-4b · {MACHINE}", CANDIDATE, 81.0))
        self.assertEqual(runs[f"trend:{MACHINE}:qwen35-4b:reference"]["metrics"][self.cell], 161.0)

        job = runs["job:job_1"]
        self.assertEqual((job["tags"]["eval.phase"], job["tags"]["eval.verification_state"], job["tags"]["eval.trigger"],
                          job["params"]["machine_type"], job["params"]["models"]),
                         ("campaign", "verified", "nightly", MACHINE, "qwen35-4b"))
        self.assertEqual(arm["candidate"]["tags"]["eval.job_run"], ids["job"])
        self.assertEqual({name for run_id, name in tracking.files if run_id == ids["job"]},
                         {"n1-performance.json", "n1-rows.jsonl", "plan.json", "n1-logs"})

    def test_a_moved_pin_measures_each_commit_beside_llama_cpp_at_its_own_pin(self):
        _, runs, _ = self.recorded(admitted(baseline_reference="d" * 40))
        old = runs["job:job_1:baseline-reference"]
        self.assertEqual((old["tags"]["arm.role"], old["name"]),
                         ("baseline-reference", "llama-server (baseline pin) · qwen35-4b · " + "d" * 12))
        self.assertNotIn("view.current", old["tags"])
        self.assertAlmostEqual(runs["job:job_1:candidate"]["metrics"][self.beside_llama], 81 / 161)
        self.assertAlmostEqual(runs["job:job_1:baseline"]["metrics"][self.beside_llama], 101 / 201)
        self.assertEqual(runs[f"trend:{MACHINE}:qwen35-4b:reference"]["metrics"][self.cell], 161.0)

    def test_a_copy_of_tonights_commit_is_noise_and_never_current(self):
        _, runs, _ = self.recorded(admitted(baseline=CANDIDATE))
        copy = runs["job:job_1:baseline"]
        self.assertEqual((copy["tags"]["arm.role"], copy["name"]),
                         ("noise", "Skippy main (A/A copy) · qwen35-4b · " + "a" * 12))
        self.assertNotIn("view.current", copy["tags"])
        self.assertEqual(runs[f"trend:{MACHINE}:qwen35-4b:main"]["metrics"][self.cell], 81.0)

    def test_a_tracked_branch_is_the_line_and_main_beside_it_is_its_baseline(self):
        _, runs, _ = self.recorded(admitted(), branches={"candidate": "gen-ai-semconv"})
        line, beside = runs["job:job_1:candidate"], runs["job:job_1:baseline"]
        self.assertEqual((line["tags"]["arm.role"], line["name"], line["params"]["skippy_line"]),
                         ("main", "Skippy gen-ai-semconv · qwen35-4b · " + "a" * 12, "gen-ai-semconv"))
        self.assertEqual((beside["tags"]["arm.role"], beside["name"]),
                         ("baseline", "Skippy main (baseline) · qwen35-4b · " + "b" * 12))
        # the trend follows the tracked line, not the commit it was compared with
        self.assertEqual(runs[f"trend:{MACHINE}:qwen35-4b:main"]["metrics"][self.cell], 81.0)

    def test_beside_a_pull_request_main_keeps_its_own_role(self):
        _, runs, _ = self.recorded(admitted(), pull_requests={"candidate": 130})
        head, main = runs["job:job_1:candidate"], runs["job:job_1:baseline"]
        self.assertEqual((head["tags"]["arm.role"], head["name"], head["tags"]["view.current"]),
                         ("branch", "Skippy PR #130 · qwen35-4b · " + "a" * 12, "true"))
        self.assertEqual((main["tags"]["arm.role"], main["name"], main["tags"]["view.current"]),
                         ("main", "Skippy main · qwen35-4b · " + "b" * 12, "true"))
        self.assertEqual(runs[f"trend:{MACHINE}:qwen35-4b:main"]["metrics"][self.cell], 101.0)

    def test_a_moved_pin_measures_the_baseline_arm_at_its_own_pin_whatever_its_role(self):
        moved = admitted(baseline_reference="d" * 40)
        _, runs, _ = self.recorded(moved, pull_requests={"candidate": 130})
        head, main = runs["job:job_1:candidate"], runs["job:job_1:baseline"]
        self.assertEqual((head["tags"]["arm.role"], main["tags"]["arm.role"]), ("branch", "main"))
        self.assertAlmostEqual(head["metrics"][self.beside_llama], 81 / 161)
        self.assertAlmostEqual(main["metrics"][self.beside_llama], 101 / 201)
        # the pull request's pin does not reach main's trend
        self.assertAlmostEqual(runs[f"trend:{MACHINE}:qwen35-4b:main"]["metrics"][self.beside_llama], 101 / 201)

        _, runs, _ = self.recorded(moved, standing="diagnostic")
        self.assertEqual(runs["job:job_1:baseline"]["tags"]["arm.role"], "diagnostic")
        self.assertAlmostEqual(runs["job:job_1:baseline"]["metrics"][self.beside_llama], 101 / 201)
        self.assertAlmostEqual(runs["job:job_1:candidate"]["metrics"][self.beside_llama], 81 / 161)

    def test_an_unchecked_job_awaits_audit_and_a_diagnostic_one_stays_out_of_the_view(self):
        _, runs, _ = self.recorded(admitted(), standing="unaudited")
        self.assertEqual(runs["job:job_1"]["tags"]["eval.verification_state"], "completed, awaiting audit")
        _, runs, _ = self.recorded(admitted(), standing="diagnostic")
        self.assertEqual((runs["job:job_1"]["tags"]["eval.phase"], runs["job:job_1:candidate"]["tags"]["arm.role"]),
                         ("diagnostic", "diagnostic"))
        self.assertEqual([key for key in runs if key.startswith("trend:")], [])
        self.assertEqual([key for key, held in runs.items() if "view.current" in held["tags"]], [])

    def test_a_run_left_unfinished_stops_the_recording(self):
        tracking, plan = Memory(), admitted()
        tracking.create("left over", {"eval.key": "job:job_1"})
        with TemporaryDirectory() as directory:
            write_job(Path(directory), plan, measured(plan))
            with self.assertRaisesRegex(RuntimeError, "inspect it"):
                record_job(tracking, Path(directory), "n1", "job_1", "verified")

    def test_a_job_whose_read_back_failed_is_not_taken_as_recorded_on_a_retry(self):
        tracking, plan = Memory(), admitted()
        with TemporaryDirectory() as directory:
            write_job(Path(directory), plan, measured(plan))
            stored = tracking.artifact_sha256
            # the server holds other bytes than the evidence for the job's rows
            tracking.artifact_sha256 = lambda run_id, name: ("0" * 64 if name == "n1-rows.jsonl"
                                                              else stored(run_id, name))
            with self.assertRaisesRegex(RuntimeError, "differs from the local copy"):
                record_job(tracking, Path(directory), "n1", "job_1", "verified")
            tracking.artifact_sha256 = stored
            with self.assertRaisesRegex(RuntimeError, "read-back never passed"):
                record_job(tracking, Path(directory), "n1", "job_1", "verified")

    def night_of(self, mode, baseline):
        result = measured(admitted(), rate={**self.rate, "candidate": 70.0})
        lane = {**{field: LANE[field] for field in ("id", "backend", "node", "model")}, "job": "job_1",
                "ran_on": LANE["node"], "host": "Apple M3 Ultra", "checks": [], "cells": cells(result, mode)}
        return night(CANDIDATE, baseline, mode, [lane])

    def test_the_night_is_a_run_with_its_counts_cells_log_and_record(self):
        tracking, report = Memory(), self.night_of("commits", BASELINE)
        run = {"url": "https://github.example/runs/11", "id": "11", "attempt": "1"}
        with TemporaryDirectory() as directory:
            files = [Path(directory) / "nightly.json", Path(directory) / "nightly.md"]
            files[0].write_text(json.dumps(report), encoding="utf-8")
            files[1].write_text(markdown(report), encoding="utf-8")
            first = record_night(tracking, report, markdown(report), files, run, {"metal-studio": "run9"})
            self.assertEqual(record_night(tracking, report, markdown(report), files, run, {}), first)
            quiet = self.night_of("noise", CANDIDATE)
            record_night(tracking, quiet, markdown(quiet), files, {**run, "attempt": "2"}, {})
        runs = tracking.keyed()
        held = runs["nightly:11:1"]
        self.assertEqual((held["name"], held["status"]),
                         ("nightly · Skippy main " + "a" * 12 + " against " + "b" * 12, "FINISHED"))
        self.assertEqual([held["tags"][name] for name in ("eval.phase", "nightly.outcome", "eval.verification_state",
                                                          "nightly.candidate", "nightly.baseline", "ci.run")],
                         ["nightly", "regressed", "verified", CANDIDATE, BASELINE, run["url"]])
        self.assertEqual((held["metrics"]["regressions"], held["metrics"]["cells"]), (7.0, 21.0))
        self.assertAlmostEqual(held["metrics"]["vs_previous/metal-studio/output_tok_s/c4-short"], 71 / 101)
        self.assertEqual(held["metrics"]["vs_previous/metal-studio/ttft_ms_p50/c4-short"], 1.0)
        for expected in ("## Regressions", "## Recorded jobs", "- metal-studio: link:run9"):
            self.assertIn(expected, held["tags"]["mlflow.note.content"])
        self.assertEqual({name for run_id, name in tracking.files if run_id == first}, {"nightly.json", "nightly.md"})
        noise = runs["nightly:11:2"]
        self.assertEqual((noise["name"], noise["tags"]["nightly.outcome"]),
                         ("nightly · Skippy main " + "a" * 12 + " against itself", "noise"))
        self.assertIn("spread/metal-studio/output_tok_s/c4-short", noise["metrics"])
        self.assertEqual([key for key in noise["metrics"] if key.startswith("vs_previous/")], [])

    def test_a_log_longer_than_a_description_holds_is_cut_at_a_line_and_keeps_its_jobs(self):
        self.assertEqual(night_note("short\n", []), "short\n")
        long = "".join(f"| row {index} |\n" for index in range(2000))
        note = night_note(long, ["- metal-studio: link:run9"])
        self.assertLessEqual(len(note), NOTE_LIMIT)
        self.assertTrue(note.startswith("| row 0 |\n| row 1 |\n"))
        self.assertTrue(note.endswith("|\n\nThe rest of this log is in the attached nightly.md.\n"
                                      "\n## Recorded jobs\n\n- metal-studio: link:run9\n"))


class RecorderTests(unittest.TestCase):
    def test_record_marks_a_job_verified_only_when_its_checks_held(self):
        record, plan = run_path(RECORDER)["record"], admitted()
        result = measured(plan, rate={"candidate": 80.0})
        environment = {"RUN_URL": "https://github.example/runs/11", "GITHUB_RUN_ID": "11", "GITHUB_RUN_ATTEMPT": "1"}
        for checks, state in (([], "verified"),
                              (["baseline ran without --kv-pool-tokens"], "completed, awaiting audit")):
            tracking = Memory()
            lane = {**{field: LANE[field] for field in ("id", "backend", "node", "model")}, "job": "job_1",
                    "host": "Apple M3 Ultra", "checks": checks, "cells": cells(result, "commits")}
            unfinished = {**lane, "id": "cuda-spark", "job": None, "host": None, "cells": [],
                          "checks": ["its job did not finish, so there is nothing to compare"]}
            report = night(CANDIDATE, BASELINE, "commits", [lane, unfinished])
            with TemporaryDirectory() as directory:
                root = Path(directory)
                (root / "inference-performance-metal-studio-11-1").mkdir()
                write_job(root / "inference-performance-metal-studio-11-1", plan, result)
                (root / "nightly").mkdir()
                (root / "nightly/nightly.json").write_text(json.dumps(report), encoding="utf-8")
                (root / "nightly/nightly.md").write_text(markdown(report), encoding="utf-8")
                both = [LANE, {**LANE, "id": "cuda-spark", "node": "n2"}]
                with patch.dict(record.__globals__, Experiment=lambda: tracking, lanes=lambda: both), \
                        patch.dict("os.environ", environment):
                    record(root)
            runs = tracking.keyed()
            self.assertEqual((runs["job:job_1"]["tags"]["eval.verification_state"], runs["job:job_1"]["tags"]["ci.run"]),
                             (state, environment["RUN_URL"]))
            note = runs["nightly:11:1"]["tags"]["mlflow.note.content"]
            self.assertIn(f'- metal-studio: link:{tracking.find("job:job_1").run_id}', note)
            self.assertNotIn("- cuda-spark: link:", note)

    def test_a_search_names_its_parameters_and_tags_and_refuses_a_quote(self):
        where = run_path(RECORDER)["where"]
        self.assertEqual(where({"machine_type": MACHINE}, {"arm.role": "main"}, {"arm.role": "ceiling"}),
                         f"params.machine_type = '{MACHINE}' and tags.`arm.role` = 'main' "
                         "and tags.`arm.role` != 'ceiling'")
        self.assertEqual(where({}, {"eval.key": "job:job_1"}, None), "tags.`eval.key` = 'job:job_1'")
        for value in ("it's", 4):
            with self.assertRaises(ValueError):
                where({"model": value}, {}, None)

    def test_an_error_is_printed_without_the_server_its_experiment_or_its_account(self):
        redacted = run_path(RECORDER)["redacted"]
        environment = {"MLFLOW_TRACKING_URI": "https://tracking.example.test/",
                       "MLFLOW_EXPERIMENT_NAME": "Some experiment", "MLFLOW_TRACKING_USERNAME": "someone@example.test"}
        with patch.dict("os.environ", environment):
            text = redacted("GET https://tracking.example.test/api failed (host='tracking.example.test'), "
                            "in Some experiment, as someone@example.test")
        for private in ("tracking.example.test", "Some experiment", "someone@"):
            self.assertNotIn(private, text)
        self.assertIn("[withheld]", text)

    def test_what_the_client_writes_reaches_the_public_log_without_the_server_or_a_runs_address(self):
        recorder = run_path(RECORDER)
        environment = {"MLFLOW_TRACKING_URI": "https://tracking.example.test", "MLFLOW_TRACKING_USERNAME": "someone"}
        log = io.StringIO()
        with patch.dict("os.environ", environment):
            recorder["client_settings"]()
            # the client's own switch for the link it prints when a run ends
            self.assertEqual(os.environ["MLFLOW_SUPPRESS_PRINTING_URL_TO_STDOUT"], "true")
            public = recorder["Public"](log)
            print("View run nightly at: https://tracking.example.test/#/experiments/40/runs/0123abcd", file=public)
            print("Connection to tracking.example.test timed out", file=public)
        self.assertEqual(log.getvalue(), "View run nightly at: [withheld]/[withheld]\n"
                                         "Connection to [withheld] timed out\n")


class VerdictTests(unittest.TestCase):
    clean = {"regressions": 0, "unverified": 0}

    def test_a_night_passes_only_when_every_lane_held_skippy_did_not_regress_and_it_was_recorded(self):
        def passed(mode, totals=None, **results):
            return verdict(mode, results, totals)[0]

        finished = {"plan": "success", "measure": "success", "report": "success", "record": "success",
                    "publish": "success"}
        self.assertTrue(passed("commits", self.clean, **finished))
        self.assertTrue(passed("noise", self.clean, **finished))
        self.assertTrue(passed("unchanged", plan="success", measure="skipped", report="skipped",
                               record="skipped", publish="skipped"))
        for mode, change in (("commits", {"plan": "failure"}), ("", {}), ("commits", {"measure": "failure"}),
                             ("commits", {"measure": "cancelled"}), ("noise", {"measure": "skipped"}),
                             ("commits", {"report": "failure"}), ("commits", {"report": "skipped"}),
                             ("commits", {"record": "failure"}), ("noise", {"record": "skipped"}),
                             ("commits", {"publish": "failure"}), ("noise", {"publish": "skipped"})):
            self.assertFalse(passed(mode, self.clean, **{**finished, **change}), (mode, change))
        self.assertFalse(passed("commits", None, **finished))
        self.assertFalse(passed("commits", {**self.clean, "regressions": 1}, **finished))
        self.assertFalse(passed("commits", {**self.clean, "unverified": 1}, **finished))
        self.assertIn("2 cell(s)", verdict("commits", finished, {**self.clean, "regressions": 2})[1])

    def test_the_verdict_step_fails_the_run_unless_the_report_handed_on_clean_counts(self):
        settle = run_path(SCRIPT)["settle"]
        environment = {"PLAN": "success", "MODE": "commits", "MEASURE": "success", "REPORT": "success",
                       "RECORD": "success", "PUBLISH": "success", "REGRESSIONS": "0", "UNVERIFIED": "0",
                       "GITHUB_STEP_SUMMARY": ""}
        with patch.dict("os.environ", environment):
            settle()
            for change in ({"REGRESSIONS": "2"}, {"UNVERIFIED": "1"}, {"REGRESSIONS": ""}, {"REPORT": "failure"},
                           {"RECORD": "failure"}, {"PUBLISH": "failure"}):
                with patch.dict("os.environ", change):
                    with self.assertRaises(SystemExit):
                        settle()


class MultiHostPoolTests(unittest.TestCase):
    def test_pool_and_hardware_guarded_lanes_validate_and_normalize(self):
        config = {
            "schema_version": 1,
            "rounds": 3,
            "lanes": [
                {"id": "metal-pool", "backend": "metal", "nodes": ["macmini-a", "macmini-b"],
                 "hardware": "Apple M5 Pro", "model": "qwen35-9b", "servers": ["lanes1"]},
                {"id": "cuda-any", "backend": "cuda", "node": None,
                 "hardware": "NVIDIA GB10", "model": "qwen35-9b", "servers": ["lanes1"]},
                {"id": "cuda-pin", "backend": "cuda-x86", "node": "lab-a33338", "model": "qwen35-4b"},
            ],
        }
        with patch.object(performance_nightly, "read_json", return_value=config):
            parsed = lanes()
        self.assertEqual(parsed[0]["node"], None)
        self.assertEqual(parsed[0]["nodes"], ["macmini-a", "macmini-b"])
        self.assertEqual(parsed[0]["hardware"], "Apple M5 Pro")
        self.assertEqual((parsed[1]["node"], parsed[1]["nodes"], parsed[1]["hardware"]),
                         (None, [], "NVIDIA GB10"))
        self.assertEqual((parsed[2]["node"], parsed[2]["nodes"]), ("lab-a33338", ["lab-a33338"]))

        rows = matrix(parsed)["include"]
        self.assertEqual((rows[0]["nodes"], rows[0]["node_pool"]), ("macmini-a,macmini-b", True))
        self.assertEqual((rows[1]["nodes"], rows[1]["node_pool"]), ("", False))
        self.assertEqual((rows[2]["nodes"], rows[2]["node_pool"]), ("lab-a33338", False))

        arm_list = performance_plan.arms(CANDIDATE, BASELINE, PIN)
        spec = performance_plan.job_spec("d" * 40, arm_list, ["qwen35-9b"], 3, parsed[0]["nodes"], "pool",
                                         backend="metal", servers=["lanes1"])
        self.assertEqual(spec["target"]["num_nodes"], 1)
        self.assertEqual(spec["target"]["nodes"], ["macmini-a", "macmini-b"])

        bad_configs = [
            # overlapping host across two pools
            {**config, "lanes": [
                {"id": "a", "backend": "metal", "nodes": ["m1", "m2"], "model": "qwen35-9b"},
                {"id": "b", "backend": "metal", "node": "m2", "model": "qwen35-9b"},
            ]},
            # both node and nodes
            {**config, "lanes": [
                {"id": "a", "backend": "metal", "node": "m1", "nodes": ["m1", "m2"], "model": "qwen35-9b"},
            ]},
            # duplicate inside pool
            {**config, "lanes": [
                {"id": "a", "backend": "metal", "nodes": ["m1", "m1"], "model": "qwen35-9b"},
            ]},
            # empty pool
            {**config, "lanes": [
                {"id": "a", "backend": "metal", "nodes": [], "model": "qwen35-9b"},
            ]},
            # unpinned without hardware
            {**config, "lanes": [
                {"id": "a", "backend": "metal", "node": None, "model": "qwen35-9b"},
            ]},
            # unpinned on pin_required backend
            {**config, "lanes": [
                {"id": "a", "backend": "cuda-x86", "node": None, "hardware": "NVIDIA GeForce RTX 5080",
                 "model": "qwen35-4b"},
            ]},
        ]
        for bad in bad_configs:
            with patch.object(performance_nightly, "read_json", return_value=bad):
                with self.assertRaises(ValueError):
                    lanes()

    def test_audit_accepts_any_pool_member_and_enforces_hardware_guard(self):
        plan = admitted(servers=["lanes1"])
        record = measured(plan)
        record["host"] = {"node": "macmini-b", "chip": "Apple M5 Pro", "backend": "metal"}
        self.assertEqual(audit(plan, record, ["macmini-a", "macmini-b"], hardware="Apple M5 Pro"), [])
        self.assertEqual(audit(plan, record, None, hardware="Apple M5 Pro"), [])

        wrong_node = audit(plan, record, ["macmini-a", "macmini-c"], hardware="Apple M5 Pro")
        self.assertEqual(wrong_node, ["it ran on macmini-b, not in the allowed pool (macmini-a, macmini-c)"])

        wrong_hw = audit(plan, record, ["macmini-a", "macmini-b"], hardware="Apple M3 Ultra")
        self.assertEqual(wrong_hw, ["it ran on Apple M5 Pro, not the required Apple M3 Ultra"])

        record["host"] = {"node": "macmini-b", "backend": "metal"}
        missing_hw = audit(plan, record, ["macmini-a", "macmini-b"], hardware="Apple M5 Pro")
        self.assertEqual(missing_hw, ["it ran on unknown hardware, not the required Apple M5 Pro"])

    def test_unseen_hostname_resolves_hardware_tier_noise_floor(self):
        cfg = load_noise_config()
        tol, source = effective_tolerance(cfg, "spark-999999", "cuda", "qwen35-9b", "single-short",
                                          "output_tok_s", hardware="NVIDIA GB10")
        self.assertAlmostEqual(float(tol * 100), 5.59, places=2)
        self.assertEqual(source, "hardware:NVIDIA GB10:output_tok_s")

    def test_machine_a_b_a_isolates_series_changes_while_confirming_ab_regressions_across_hosts(self):
        cfg = load_noise_config()
        pool_lane = {"id": "metal-pool", "backend": "metal", "node": None,
                     "nodes": ["macmini-a", "macmini-b"], "hardware": "Apple M5 Pro",
                     "model": "qwen35-9b", "servers": ["lanes1"], "trace": False, "rounds": 3}

        # Night 1 on Machine A: Skippy drops 20% (> 10.8% Apple M5 Pro floor), unconfirmed on first night
        with TemporaryDirectory() as tmp:
            plan = {"arms": performance_plan.arms(CANDIDATE, BASELINE, PIN), "models": ["qwen35-9b"],
                    "rounds": 3, "trace": False, "servers": ["lanes1"], "jobs": [{"label": "pool"}]}

            def run_night(node, cand_rate, base_rate, prior_reports):
                rec = measured(plan, rate={"candidate": cand_rate, "baseline": base_rate, "reference": 100.0})
                rec["host"] = {"node": node, "chip": "Apple M5 Pro", "backend": "metal"}
                d = Path(tmp) / f"{node}-{cand_rate}-{len(prior_reports)}"
                d.mkdir()
                (d / "plan.json").write_text(json.dumps(plan), encoding="utf-8")
                (d / "jobs.json").write_text(json.dumps([{"id": f"job_{node}"}]), encoding="utf-8")
                (d / "pool-performance.json").write_text(json.dumps(rec), encoding="utf-8")
                sc, pr = extract_nightly_history(prior_reports)
                lr = lane_report(pool_lane, d, CANDIDATE, BASELINE, "commits",
                                 noise_config=cfg, series_changes=sc, previous_regressions=pr)
                return night(CANDIDATE, BASELINE, "commits", [lr])

            n1 = run_night("macmini-a", 80.0, 100.0, [])
            cell1 = next(c for c in n1["lanes"][0]["cells"] if c["metric"] == "output_tok_s")
            self.assertEqual((cell1["state"], cell1["confirmed"]), ("unconfirmed", False))

            # Night 2 on Machine B (different absolute speed 160 vs 200, still -20% A/B): confirms regression!
            n2 = run_night("macmini-b", 160.0, 200.0, [n1])
            cell2 = next(c for c in n2["lanes"][0]["cells"] if c["metric"] == "output_tok_s")
            self.assertEqual((cell2["state"], cell2["confirmed"]), ("regressed", True))
            self.assertEqual(n2["totals"]["regressions"], 1)

            # Night 3 back on Machine A (100 vs 100): series_changes must NOT mix Machine A (80) and Machine B (160)
            sc3, _ = extract_nightly_history([n2, n1])
            key_a = ("metal-pool", "macmini-a", "qwen35-9b", "lanes1", "single-short", "output_tok_s")
            key_b = ("metal-pool", "macmini-b", "qwen35-9b", "lanes1", "single-short", "output_tok_s")
            self.assertNotIn(key_a, sc3)
            self.assertNotIn(key_b, sc3)
            n3 = run_night("macmini-a", 84.0, 84.0, [n2, n1])
            sc4, _ = extract_nightly_history([n3, n2, n1])
            # Only Machine A's own consecutive runs (80 -> 84 => +5%) appear in Machine A's series_changes
            self.assertEqual(len(sc4[key_a]), 1)
            self.assertAlmostEqual(float(sc4[key_a][0]), (85.0 - 81.0) / 81.0, places=4)
            self.assertNotIn(key_b, sc4)

    def test_parity_ratio_for_throughput_and_latency_renders_in_markdown(self):
        samples = (
            rounds("baseline", (100, 100, 100), "output_tok_s")
            + rounds("candidate", (120, 120, 120), "output_tok_s")
            + rounds("reference", (100, 100, 100), "output_tok_s")
            + rounds("baseline", (50, 50, 50), "ttft_ms_p50")
            + rounds("candidate", (40, 40, 40), "ttft_ms_p50")
            + rounds("reference", (50, 50, 50), "ttft_ms_p50")
            + rounds("baseline", (10, 10, 10), "itl_ms_p50")
            + rounds("candidate", (20, 20, 20), "itl_ms_p50")
            + rounds("reference", (10, 10, 10), "itl_ms_p50")
        )
        found = {c["metric"]: c for c in cells({"samples": samples}, "commits")}
        self.assertAlmostEqual(found["output_tok_s"]["parity_pct"], 120.0)
        self.assertAlmostEqual(found["ttft_ms_p50"]["parity_pct"], 125.0)
        self.assertAlmostEqual(found["itl_ms_p50"]["parity_pct"], 50.0)

        report = night(CANDIDATE, BASELINE, "commits", [
            {**LANE, "ran_on": "n1", "host": "Apple M3 Ultra", "job": "job_1",
             "checks": [], "cells": list(found.values())},
        ])
        rendered = markdown(report)
        self.assertIn("## Skippy vs llama.cpp parity", rendered)
        self.assertIn("| metal-studio | n1 | qwen35-4b | 120.0% | 125.0% | 50.0% |", rendered)


if __name__ == "__main__":
    unittest.main()
