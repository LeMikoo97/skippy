"""Offline contract tests for the 20-request Mooncake PR micro-trace."""

import io
import json
import os
import unittest
from pathlib import Path
from runpy import run_path
from tempfile import TemporaryDirectory
from unittest.mock import Mock, patch

from lib import inference_pr_trace as pr_trace
from lib import inference_probe, inference_throughput
from lib.inference_inputs import fixture
from lib.jy_qualification import Pilot


def valid_summary(requests=pr_trace.PR_TRACE_REQUESTS):
    return {
        "is_complete": True,
        "request_count": {"avg": float(requests)},
        "request_error_rate": {"avg": 0.0},
        "error_summary": [],
        "output_token_throughput": {"avg": 180.5},
        "time_to_first_token": {"p50": 42.1},
        "inter_token_latency": {"p50": 18.4},
        "request_throughput": {"avg": 1.4},
    }


def valid_jsonl_lines(requests=pr_trace.PR_TRACE_REQUESTS):
    lines = [{"metadata": {"benchmark_phase": "warmup"}, "metrics": {"output_sequence_length": 128}}]
    for idx in range(requests):
        lines.append({
            "metadata": {"benchmark_phase": "profiling"},
            "metrics": {"output_sequence_length": 128},
            "index": idx,
        })
    return lines


def valid_receipt(sha="a" * 40):
    return {
        "schema_version": 1,
        "workload": pr_trace.PR_TRACE_WORKLOAD,
        "source_sha": sha,
        "configuration": pr_trace.PR_TRACE_CONFIGURATION,
        "trace_sha256": pr_trace.trace_digest(),
        "concurrency": pr_trace.PR_TRACE_CONCURRENCY,
        "requests": pr_trace.PR_TRACE_REQUESTS,
        "output_tok_s": 180.5,
        "ttft_ms_p50": 42.1,
        "itl_ms_p50": 18.4,
        "request_per_s": 1.4,
    }


class PRTraceFixtureTests(unittest.TestCase):
    def setUp(self):
        self.rows = pr_trace.read_trace_rows()

    def validate_fixture(self):
        receipt = valid_receipt()
        pr_trace.validate_pr_trace(
            receipt, receipt["source_sha"], receipt["configuration"], receipt["trace_sha256"]
        )

    def test_trace_context_includes_session_history_and_live_responses(self):
        with patch.object(pr_trace, "PR_TRACE_CONTEXT", 4096):
            with self.assertRaisesRegex(ValueError, "s0 turn 4.*6528.*4096"):
                self.validate_fixture()
        self.assertEqual(pr_trace.PR_TRACE_CONTEXT, 8192)
        self.validate_fixture()

    def test_interleaved_sessions_include_template_allowance_at_context_boundary(self):
        rows = sorted(self.rows, key=lambda row: row["input_length"])
        with patch.object(pr_trace, "PR_TRACE_CONTEXT", 6528):
            pr_trace._validate_trace_rows(rows)
        with patch.object(pr_trace, "PR_TRACE_CONTEXT", 6527):
            with self.assertRaisesRegex(ValueError, "s0 turn 4.*6528.*6527"):
                pr_trace._validate_trace_rows(rows)

    def test_rows_without_session_ids_are_independent(self):
        for row in self.rows:
            del row["session_id"]
        with patch.object(pr_trace, "PR_TRACE_CONTEXT", 4096):
            pr_trace._validate_trace_rows(self.rows)

    def test_rejects_partial_block_reused_as_full_block(self):
        self.rows[2]["hash_ids"][-1] = self.rows[3]["hash_ids"][3]
        with patch.object(pr_trace, "read_trace_rows", return_value=self.rows):
            with self.assertRaisesRegex(ValueError, "1003.*256.*512"):
                self.validate_fixture()

    def test_rejects_cross_session_length_conflict_before_download(self):
        self.rows[6]["hash_ids"][-1] = 1003
        with patch.object(pr_trace, "read_trace_rows", return_value=self.rows), \
                patch.object(pr_trace, "command") as command:
            with self.assertRaisesRegex(ValueError, "1003.*512.*256"):
                pr_trace.run_pr_trace("model", {}, Path("."), "a" * 40, pr_trace.PR_TRACE_CONFIGURATION)
            command.assert_not_called()

    def test_rejects_malformed_rows(self):
        for ids in ([], [100], [100, 1001, 1002], [100, 100], [100, -1], [100, 2**64], [100, True]):
            with self.subTest(ids=ids), patch.object(pr_trace, "read_trace_rows", return_value=self.rows):
                self.rows[1]["hash_ids"] = ids
                with self.assertRaisesRegex(ValueError, "row 2"):
                    self.validate_fixture()
        self.rows[1] = {}
        with patch.object(pr_trace, "read_trace_rows", return_value=self.rows):
            with self.assertRaisesRegex(ValueError, "row 2"):
                self.validate_fixture()

    def test_committed_trace_has_20_valid_multi_turn_rows(self):
        self.validate_fixture()
        self.assertEqual(len(self.rows), pr_trace.PR_TRACE_REQUESTS)
        sessions = {}
        for row in self.rows:
            self.assertEqual(set(row), {"session_id", "input_length", "output_length", "hash_ids"})
            self.assertGreater(row["input_length"], 0)
            self.assertGreater(row["output_length"], 0)
            self.assertLessEqual(row["input_length"] + row["output_length"], 2688)
            self.assertEqual(row["hash_ids"][0], 100)
            sessions.setdefault(row["session_id"], []).append(row)
        self.assertEqual(len(sessions), 5)
        self.assertEqual(len({turns[2]["hash_ids"][-1] for turns in sessions.values()}), 5)
        for turns in sessions.values():
            self.assertEqual(len(turns), 4)
            for prev, curr in zip(turns, turns[1:]):
                self.assertGreater(curr["input_length"], prev["input_length"])
                full_blocks = prev["input_length"] // pr_trace.PR_TRACE_BLOCK_SIZE
                self.assertEqual(curr["hash_ids"][:full_blocks], prev["hash_ids"][:full_blocks])
            self.assertNotIn(turns[2]["hash_ids"][-1], turns[3]["hash_ids"])


class PRTraceManifestTests(unittest.TestCase):
    def test_only_trace_server_uses_8192_token_context(self):
        execute = run_path(str(pr_trace.ROOT / "scripts/inference-execute.py"))["execute"]
        configuration = pr_trace.PR_TRACE_CONFIGURATION
        start, trace = Mock(), Mock(return_value=valid_receipt("a" * 40))
        with TemporaryDirectory() as tmp, patch.dict(os.environ, JIANYANG_ARTIFACT_DIR=tmp, JIANYANG_ROLE=""), \
                patch.object(os, "geteuid", return_value=1000), patch.dict(execute.__globals__, {
                    "authority": lambda: ("a" * 40, "GB10"),
                    "plan": lambda *_: {"rows": [{"id": configuration}], "performance_claim": False},
                    "record": Mock(), "reset_memory": Mock(), "wait_until_ready": Mock(),
                    "admit": Mock(), "port_available": Mock(), "start": start, "stop": Mock(),
                    "wait_for": Mock(), "offload": Mock(), "score": Mock(), "responses": Mock(),
                    "streaming": Mock(), "measure": Mock(), "run_pr_trace": trace,
                }):
            execute("pr", "qwen35-4b", "standalone")
            receipt = json.loads((Path(tmp) / "qualification.json").read_text())
            self.assertEqual(receipt["pr_trace_receipt"], trace.return_value)
        commands = [call.args[0] for call in start.call_args_list]
        self.assertEqual([args[args.index("--ctx-size") + 1] for args in commands], ["4096", "8192"])
        self.assertEqual(trace.call_args.args[-1], configuration)

    def test_validate_pr_trace_accepts_valid_and_rejects_tampering(self):
        sha = "a" * 40
        base = valid_receipt(sha)
        pr_trace.validate_pr_trace(base, sha, pr_trace.PR_TRACE_CONFIGURATION, base["trace_sha256"])

        bad_cases = [
            lambda d: d.update(source_sha="b" * 40),
            lambda d: d.update(configuration="other-standalone"),
            lambda d: d.update(trace_sha256="0" * 64),
            lambda d: d.update(requests=19),
            lambda d: d.update(concurrency=1),
            lambda d: d.update(output_tok_s=0),
            lambda d: d.update(ttft_ms_p50=float("nan")),
            lambda d: d.pop("itl_ms_p50"),
            lambda d: d.update(extra_field=1),
        ]
        for mutate in bad_cases:
            copy = dict(base)
            mutate(copy)
            with self.assertRaises(ValueError):
                pr_trace.validate_pr_trace(copy, sha, pr_trace.PR_TRACE_CONFIGURATION, base["trace_sha256"])

    def test_parse_pr_trace_exports_fails_closed_on_cut_short_or_errors(self):
        with TemporaryDirectory() as tmp:
            directory = Path(tmp)
            (directory / "profile_export_aiperf.json").write_text(json.dumps(valid_summary()), encoding="utf-8")
            (directory / "profile_export.jsonl").write_text(
                "\n".join(json.dumps(row) for row in valid_jsonl_lines()), encoding="utf-8"
            )
            metrics = pr_trace.parse_pr_trace_exports(directory)
            self.assertEqual(metrics["output_tok_s"], 180.5)

            # Cut-short stream (missing output_sequence_length)
            cut_short = valid_jsonl_lines()
            cut_short[1]["metrics"].pop("output_sequence_length")
            (directory / "profile_export.jsonl").write_text(
                "\n".join(json.dumps(row) for row in cut_short), encoding="utf-8"
            )
            with self.assertRaisesRegex(ValueError, "cut short"):
                pr_trace.parse_pr_trace_exports(directory)

            # Error record
            errored = valid_jsonl_lines()
            errored[1]["error"] = {"code": 500, "message": "boom"}
            (directory / "profile_export.jsonl").write_text(
                "\n".join(json.dumps(row) for row in errored), encoding="utf-8"
            )
            with self.assertRaisesRegex(ValueError, "recorded error"):
                pr_trace.parse_pr_trace_exports(directory)

    def test_collect_accepts_inline_and_standalone_pr_trace_evidence(self):
        sha = "a" * 40
        model = "qwen35-4b"
        row = {"id": model + "-standalone", "mode": "standalone"}
        job = {"id": "job_test", "repo_rev": sha, "status": "succeeded",
               "runs": [{"id": "run_test", "status": "succeeded"}]}
        qualification = {"source_sha": sha, "model": model, "mode": "standalone",
                         "profile": "pr", "status": "passed", "pr_trace": True}
        cases = json.loads(Path("ci/inference-quality.json").read_text())
        response = {"timings": {"prompt_n": 3, "prompt_ms": 2, "predicted_n": 1, "predicted_ms": 3},
                    "usage": {"prompt_tokens_details": {"cached_tokens": 1}}}
        samples = [{"case": case, "response": response, "passed": True} for case in cases]
        inputs = fixture(model)
        coordinate = f'{inputs["repo"]}@{inputs["revision"]}'
        probes = {"schema_version": 1, "workload": inference_probe.WORKLOAD, "status": "passed", "samples": []}
        for index in range(3):
            pair = {}
            for warmup in (True, False):
                payload = inference_probe.payload(coordinate, index, warmup)
                pair["warmup" if warmup else "measured"] = {
                    "payload": payload, "client_ms": 10,
                    "response": {"choices": [{"message": {"content": "answer"}}],
                                 "timings": {"prompt_n": 200 + index, "prompt_ms": 2,
                                             "predicted_n": payload["max_tokens"], "predicted_ms": 3},
                                 "usage": {"prompt_tokens": 200 + index,
                                           "completion_tokens": payload["max_tokens"],
                                           "prompt_tokens_details": {"cached_tokens": 0}}}}
            probes["samples"].append(pair)
        trace = valid_receipt(sha)
        for inline in (False, True):
            with self.subTest(inline=inline), TemporaryDirectory() as directory:
                pilot = Pilot()
                artifact = {**qualification, "pr_trace_receipt": trace} if inline else qualification
                replies = [artifact, samples, probes] if inline else [artifact, samples, probes, trace]
                with patch.object(pilot, "auth", return_value="test"), \
                        patch.object(pilot.opener, "open", side_effect=[
                            io.BytesIO(json.dumps(reply).encode()) for reply in replies
                        ]) as fetch:
                    output = Path(directory)
                    inference_throughput.collect(pilot, job, row, sha, output, model)
                self.assertEqual(fetch.call_count, 3 if inline else 4)
                saved = json.loads((output / f'{row["id"]}-pr-trace.json').read_text())
                self.assertEqual(saved["job_id"], "job_test")
                self.assertEqual(saved["run_id"], "run_test")
                self.assertEqual(saved["output_tok_s"], 180.5)

    def test_run_pr_trace_omits_max_context_length_for_mooncake_trace(self):
        sha = "a" * 40
        inputs = fixture("qwen35-4b")
        metrics = {
            "output_tok_s": 180.5,
            "ttft_ms_p50": 42.1,
            "itl_ms_p50": 18.4,
            "request_per_s": 1.4,
        }
        with TemporaryDirectory() as tmp:
            root = Path(tmp)
            tokenizer_dir = root / "tokenizer"
            for name in inputs["tokenizer_files"]:
                asset = tokenizer_dir / name
                asset.parent.mkdir(parents=True, exist_ok=True)
                asset.write_text("ok", encoding="utf-8")
            output = root / "output"
            output.mkdir()

            with patch.object(pr_trace, "command", side_effect=[str(tokenizer_dir), ""]) as cmd, \
                    patch.object(pr_trace, "downloaded_path", return_value=tokenizer_dir), \
                    patch.object(pr_trace, "parse_pr_trace_exports", return_value=metrics):
                receipt = pr_trace.run_pr_trace(
                    "Qwen/Qwen3.5-4B", inputs, output, sha, pr_trace.PR_TRACE_CONFIGURATION
                )

        self.assertEqual(cmd.call_count, 2)
        args = cmd.call_args_list[1].args[0]
        self.assertNotIn("--max-context-length", args)
        self.assertEqual(args[args.index("--isl-block-size") + 1], "512")
        self.assertIn("--use-server-token-count", args)
        self.assertEqual(
            [args[args.index(flag) + 1] for flag in (
                "--custom-dataset-type",
                "--input-file",
                "--request-count",
                "--warmup-request-count",
                "--concurrency",
                "--extra-inputs",
            )],
            ["mooncake_trace", "ci/inference-pr-trace.jsonl", "20", "2", "4", "ignore_eos:true"],
        )
        self.assertEqual(receipt["output_tok_s"], 180.5)


if __name__ == "__main__":
    unittest.main()
