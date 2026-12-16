"""Offline contracts for scripts/trace-compare.py on synthetic trace exports."""

import contextlib
import importlib.util
import io
import json
import sys
import tarfile
import tempfile
import unittest
from pathlib import Path

from lib.trace_requests import summary
from lib.trace_spans import load
from lib.trace_steps import TERMS, fit, least_squares, solve

SCRIPTS = Path(__file__).resolve().parents[1]
FIXTURES = Path(__file__).resolve().parent / "fixtures" / "trace-compare"
BASE, CANDIDATE = FIXTURES / "base", FIXTURES / "candidate"


def module(path, name):
    spec = importlib.util.spec_from_file_location(name, path)
    loaded = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(loaded)
    return loaded


MAKE = module(FIXTURES / "make.py", "trace_compare_make")
CLI = module(SCRIPTS / "trace-compare.py", "trace_compare_cli")


def run_cli(*argv):
    out = io.StringIO()
    with contextlib.redirect_stdout(out):
        CLI.main(list(argv))
    return out.getvalue()


def profiled_steps(directory, name):
    trace = load(directory)[name]
    return [s for s in trace.steps if s.start >= trace.requests[2].arrival]


class Fixtures(unittest.TestCase):
    def test_committed_files_are_what_the_generator_writes(self):
        with tempfile.TemporaryDirectory() as tmp:
            MAKE.make(tmp)
            for relative in ("base/lanes4.otlp.jsonl", "candidate/lanes4-arrival.otlp.jsonl"):
                self.assertEqual((Path(tmp) / relative).read_text(),
                                 (FIXTURES / relative).read_text(), relative)


class StepModel(unittest.TestCase):
    def test_fit_recovers_the_costs_the_trace_was_built_from(self):
        model = fit(profiled_steps(BASE, "lanes4"))
        for term, tolerance in (("fixed", 0.3), ("per_row", 0.3), ("per_row_per_1k_context", 0.1),
                                ("per_prompt_token", 0.005), ("per_prompt", 0.5),
                                ("mixed", 0.6), ("mixed_per_row", 0.3)):
            self.assertAlmostEqual(model["terms"][term], MAKE.COST[term], delta=tolerance, msg=term)
        self.assertIsNone(model["terms"]["per_extra_microbatch"])
        self.assertLess(model["residual_p95"], 0.5)

    def test_prompt_only_waves_estimate_micro_batches_and_leave_mixing_out(self):
        model = fit(profiled_steps(CANDIDATE, "lanes4-arrival"))
        self.assertAlmostEqual(model["terms"]["per_extra_microbatch"], 4.0, delta=0.6)
        self.assertAlmostEqual(model["terms"]["per_prompt"], 3.0, delta=0.6)
        self.assertIsNone(model["terms"]["mixed"])
        self.assertIsNone(model["terms"]["mixed_per_row"])
        self.assertGreater(model["multi_prompt_steps"], 0)

    def test_step_kinds_and_gpu_against_host_time(self):
        data = json.loads(run_cli("steps", str(BASE), "--json"))["lanes4"]
        kinds = data["kinds"]
        self.assertGreater(kinds["mixed"]["steps"], 0)
        self.assertEqual(kinds["mixed"]["prompts"], 1)
        self.assertEqual(kinds["decode-only"]["rows"], 4)
        group = data["groups"][0]
        self.assertAlmostEqual(group["gpu_p50"] / group["wall_p50"], 0.75, delta=0.05)
        self.assertAlmostEqual(group["host_p50"] / group["wall_p50"], 0.25, delta=0.05)

    def test_solver_reports_singular_systems(self):
        self.assertIsNone(solve([[1.0, 2.0], [2.0, 4.0]], [1.0, 2.0]))
        coef, dropped = least_squares([[1.0, 0.0, 1.0], [1.0, 0.0, 2.0], [1.0, 0.0, 3.0]],
                                      [3.0, 5.0, 7.0])
        self.assertEqual(dropped, [1])
        self.assertAlmostEqual(coef[0], 1.0)
        self.assertAlmostEqual(coef[2], 2.0)
        self.assertEqual(len(TERMS), 8)

    def test_out_of_step_ane_spans_are_summarized_in_steps_output(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "dflash-ane.otlp.jsonl"
            items = [
                MAKE.span("stage.openai_generation_summary", 0.0, 50.0, span_id="0000000000000001",
                          **{"skippy.request_id": "r0", "llama_stage.first_token_ms": 10.0,
                             "llama_stage.prompt_token_count": 64, "llama_stage.completion_token_count": 4}),
                MAKE.span("stage.openai_decode_token", 49.9, 50.0, **{"skippy.request_id": "r0"}),
                MAKE.span("stage.scheduler_feature_iteration", 10.0, 20.0,
                          **{"skippy.scheduler.decode_requests": 1, "skippy.scheduler.prefill_requests": 0,
                             "skippy.scheduler.prefill_tokens": 0, "skippy.span.gpu_execute_ms": 8.0}),
                # Emitted on decode thread between scheduler steps.
                MAKE.span("ane.dflash.ingest", 21.0, 23.0),
                MAKE.span("ane.dflash.host_prep", 23.1, 24.5),
                MAKE.span("ane.dflash.embed_read", 24.5, 24.7),
                MAKE.span("ane.dflash.coreml_predict", 24.7, 34.7),
                MAKE.span("ane.dflash.coreml_predict", 36.0, 44.0),
            ]
            MAKE.write(path, items)
            data = json.loads(run_cli("steps", str(path), "--skip-requests", "0", "--json"))["dflash-ane"]
            by_name = {row["name"]: row for row in data["ane_spans"]}
            self.assertEqual(by_name["ane.dflash.coreml_predict"]["count"], 2)
            self.assertAlmostEqual(by_name["ane.dflash.coreml_predict"]["total_ms"], 18.0, places=3)
            self.assertAlmostEqual(by_name["ane.dflash.coreml_predict"]["p50_ms"], 9.0, places=3)
            self.assertAlmostEqual(by_name["ane.dflash.host_prep"]["total_ms"], 1.4, places=3)
            self.assertAlmostEqual(by_name["ane.dflash.embed_read"]["total_ms"], 0.2, places=3)
            self.assertAlmostEqual(by_name["ane.dflash.ingest"]["total_ms"], 2.0, places=3)
            markdown = run_cli("steps", str(path), "--skip-requests", "0")
            self.assertIn("ANE spans (ms):", markdown)
            self.assertIn("ane.dflash.coreml_predict", markdown)


class Requests(unittest.TestCase):
    def test_wave_policy_trades_stall_for_first_token_and_gains_cache_hits(self):
        base = summary(load(BASE)["lanes4"])
        candidate = summary(load(CANDIDATE)["lanes4-arrival"])
        self.assertEqual((base["hits"], candidate["hits"]), (0, 4))
        self.assertGreater(base["stall_mean"], 5 * candidate["stall_mean"])
        self.assertAlmostEqual(base["admit_mean"], 0.2, places=1)
        self.assertGreater(candidate["tokens_per_s"], base["tokens_per_s"])

    def test_request_rows_carry_admission_wait_stall_and_first_token(self):
        rows = json.loads(run_cli("requests", str(BASE), "--json"))["lanes4"]["requests"]
        self.assertEqual(len(rows), 10)
        first = rows[0]
        for key in ("admit_ms", "wait_ms", "prompt_steps", "stall_ms", "first_token_ms", "hit"):
            self.assertIn(key, first)
        self.assertLessEqual(first["first_token_ms"], first["total_ms"])

    def test_skip_requests_leaves_out_warm_up(self):
        rows = json.loads(run_cli("requests", str(BASE), "--skip-requests", "5", "--json"))
        self.assertEqual(len(rows["lanes4"]["requests"]), 7)

    def test_linked_steps_do_not_attribute_earlier_requests_prefill_to_later_request(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "overlap.otlp.jsonl"
            items = [
                MAKE.span("stage.openai_generation_summary", 0.0, 90.0, span_id="0000000000000001",
                          **{"skippy.request_id": "r0", "llama_stage.first_token_ms": 40.0,
                             "llama_stage.prompt_token_count": 200, "llama_stage.completion_token_count": 1}),
                MAKE.span("stage.openai_prefill", 0.0, 40.0, span_id="0000000000000011",
                          parent_span_id="0000000000000001"),
                MAKE.span("stage.openai_decode_token", 89.9, 90.0, **{"skippy.request_id": "r0"}),
                MAKE.span("stage.openai_generation_summary", 5.0, 95.0, span_id="0000000000000002",
                          **{"skippy.request_id": "r1", "llama_stage.first_token_ms": 65.0,
                             "llama_stage.prompt_token_count": 200, "llama_stage.completion_token_count": 1}),
                MAKE.span("stage.openai_prefill", 50.0, 70.0, span_id="0000000000000022",
                          parent_span_id="0000000000000002"),
                MAKE.span("stage.openai_decode_token", 94.9, 95.0, **{"skippy.request_id": "r1"}),
                MAKE.span("stage.scheduler_feature_iteration", 0.0, 20.0, links=["0000000000000011"],
                          **{"skippy.scheduler.decode_requests": 0, "skippy.scheduler.prefill_requests": 1,
                             "skippy.scheduler.prefill_tokens": 100}),
                MAKE.span("stage.scheduler_feature_iteration", 20.0, 40.0, links=["0000000000000011"],
                          **{"skippy.scheduler.decode_requests": 0, "skippy.scheduler.prefill_requests": 1,
                             "skippy.scheduler.prefill_tokens": 100}),
                MAKE.span("stage.scheduler_feature_iteration", 50.0, 70.0, links=["0000000000000022"],
                          **{"skippy.scheduler.decode_requests": 1, "skippy.scheduler.prefill_requests": 1,
                             "skippy.scheduler.prefill_tokens": 200}),
            ]
            MAKE.write(path, items)
            data = json.loads(run_cli("requests", str(path), "--skip-requests", "0", "--json"))["overlap"]
            by_id = {row["rid"]: row for row in data["requests"]}
            self.assertEqual(data["summary"]["attribution"], "linked")
            self.assertAlmostEqual(by_id["r0"]["wait_ms"], 0.0, places=3)
            self.assertEqual(by_id["r0"]["prompt_steps"], 2)
            self.assertAlmostEqual(by_id["r1"]["wait_ms"], 45.0, places=3)
            self.assertEqual(by_id["r1"]["prompt_steps"], 1)

    def test_unlinked_trace_labels_window_estimates_and_withholds_per_request_wait(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "unlinked.otlp.jsonl"
            items = [
                MAKE.span("stage.openai_generation_summary", 0.0, 90.0,
                          **{"skippy.request_id": "r0", "llama_stage.first_token_ms": 40.0,
                             "llama_stage.prompt_token_count": 200, "llama_stage.completion_token_count": 1}),
                MAKE.span("stage.openai_decode_token", 89.9, 90.0, **{"skippy.request_id": "r0"}),
                MAKE.span("stage.openai_generation_summary", 5.0, 95.0,
                          **{"skippy.request_id": "r1", "llama_stage.first_token_ms": 65.0,
                             "llama_stage.prompt_token_count": 200, "llama_stage.completion_token_count": 1}),
                MAKE.span("stage.openai_decode_token", 94.9, 95.0, **{"skippy.request_id": "r1"}),
                MAKE.span("stage.scheduler_feature_iteration", 20.0, 40.0,
                          **{"skippy.scheduler.decode_requests": 0, "skippy.scheduler.prefill_requests": 1,
                             "skippy.scheduler.prefill_tokens": 100}),
                MAKE.span("stage.scheduler_feature_iteration", 50.0, 70.0,
                          **{"skippy.scheduler.decode_requests": 1, "skippy.scheduler.prefill_requests": 1,
                             "skippy.scheduler.prefill_tokens": 200}),
            ]
            MAKE.write(path, items)
            data = json.loads(run_cli("requests", str(path), "--skip-requests", "0", "--json"))["unlinked"]
            by_id = {row["rid"]: row for row in data["requests"]}
            self.assertEqual(data["summary"]["attribution"], "window_estimate")
            self.assertNotIn("wait_mean", data["summary"])
            self.assertIsNone(by_id["r1"]["wait_ms"])
            self.assertIsNone(by_id["r1"]["prompt_steps"])
            self.assertAlmostEqual(by_id["r1"]["window_wait_est_ms"], 15.0, places=3)
            self.assertEqual(by_id["r1"]["window_prompt_steps"], 2)
            markdown = run_cli("requests", str(path), "--skip-requests", "0")
            self.assertIn("window wait est ms", markdown)
            self.assertIn("window prompt steps (est)", markdown)
            self.assertIn("no per-request step links", markdown)

    def test_partially_linked_trace_falls_back_to_window_estimate(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "partial.otlp.jsonl"
            items = [
                MAKE.span("stage.openai_generation_summary", 0.0, 90.0, span_id="0000000000000001",
                          **{"skippy.request_id": "r0", "llama_stage.first_token_ms": 20.0,
                             "llama_stage.prompt_token_count": 200, "llama_stage.completion_token_count": 1}),
                MAKE.span("stage.openai_decode_token", 89.9, 90.0, **{"skippy.request_id": "r0"}),
                # Unlinked prompt step + linked decode step must not claim linked prompt attribution.
                MAKE.span("stage.scheduler_feature_iteration", 0.0, 20.0,
                          **{"skippy.scheduler.decode_requests": 0, "skippy.scheduler.prefill_requests": 1,
                             "skippy.scheduler.prefill_tokens": 200}),
                MAKE.span("stage.scheduler_feature_iteration", 25.0, 35.0, links=["0000000000000001"],
                          **{"skippy.scheduler.decode_requests": 1, "skippy.scheduler.prefill_requests": 0,
                             "skippy.scheduler.prefill_tokens": 0}),
            ]
            MAKE.write(path, items)
            data = json.loads(run_cli("requests", str(path), "--skip-requests", "0", "--json"))["partial"]
            self.assertEqual(data["summary"]["attribution"], "window_estimate")
            self.assertIsNone(data["requests"][0]["wait_ms"])
            self.assertEqual(data["requests"][0]["window_prompt_steps"], 1)

    def test_mixed_step_decode_link_does_not_attribute_other_requests_prefill(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "mixed-decode.otlp.jsonl"
            items = [
                MAKE.span("stage.openai_generation_summary", 0.0, 90.0, span_id="0000000000000001",
                          **{"skippy.request_id": "r0", "llama_stage.first_token_ms": 40.0,
                             "llama_stage.prompt_token_count": 200, "llama_stage.completion_token_count": 1}),
                MAKE.span("stage.openai_decode", 20.0, 90.0, span_id="0000000000000012",
                          parent_span_id="0000000000000001"),
                MAKE.span("stage.openai_decode_token", 89.9, 90.0, **{"skippy.request_id": "r0"}),
                MAKE.span("stage.openai_generation_summary", 10.0, 95.0, span_id="0000000000000002",
                          **{"skippy.request_id": "r1", "llama_stage.first_token_ms": 30.0,
                             "llama_stage.prompt_token_count": 200, "llama_stage.completion_token_count": 1}),
                MAKE.span("stage.openai_prefill", 20.0, 40.0, span_id="0000000000000021",
                          parent_span_id="0000000000000002"),
                MAKE.span("stage.openai_decode_token", 94.9, 95.0, **{"skippy.request_id": "r1"}),
                # Mixed step links r0's decode span and r1's prefill span inside r0's window.
                MAKE.span("stage.scheduler_feature_iteration", 20.0, 40.0,
                          links=["0000000000000012", "0000000000000021"],
                          **{"skippy.scheduler.decode_requests": 1, "skippy.scheduler.prefill_requests": 1,
                             "skippy.scheduler.prefill_tokens": 200}),
            ]
            MAKE.write(path, items)
            data = json.loads(run_cli("requests", str(path), "--skip-requests", "0", "--json"))["mixed-decode"]
            by_id = {row["rid"]: row for row in data["requests"]}
            self.assertEqual(data["summary"]["attribution"], "linked")
            self.assertEqual(by_id["r0"]["prompt_steps"], 0)
            self.assertIsNone(by_id["r0"]["wait_ms"])
            self.assertEqual(by_id["r1"]["prompt_steps"], 1)
            self.assertAlmostEqual(by_id["r1"]["wait_ms"], 10.0, places=3)


class Compare(unittest.TestCase):
    def test_load_points_are_paired_by_name_and_suffix(self):
        text = run_cli("compare", str(BASE), str(CANDIDATE), "--suffix-b=-arrival",
                       "--name-a", "base", "--name-b", "wave")
        self.assertIn("| tokens per second |", text)
        self.assertIn("| cache hits | 0 of 10 | 4 of 10 |", text)
        self.assertIn("| per_extra_microbatch | not estimated |", text)

    def test_a_missing_load_point_is_said_not_skipped(self):
        text = run_cli("compare", str(BASE), str(CANDIDATE))
        self.assertIn("No load point named lanes4 in the second run", text)

    def test_tar_archive_reads_like_a_directory(self):
        with tempfile.TemporaryDirectory() as tmp:
            archive = Path(tmp) / "traces.tar.gz"
            with tarfile.open(archive, "w:gz") as tar:
                tar.add(BASE / "lanes4.otlp.jsonl", arcname="traces/lanes4.otlp.jsonl")
            self.assertEqual(summary(load(archive)["lanes4"]), summary(load(BASE)["lanes4"]))

    def test_empty_run_exits_with_a_message(self):
        with tempfile.TemporaryDirectory() as tmp, contextlib.redirect_stderr(io.StringIO()):
            with self.assertRaises(SystemExit) as raised:
                run_cli("steps", tmp)
        self.assertIn("no trace files", str(raised.exception))


if __name__ == "__main__":
    sys.exit(unittest.main())
