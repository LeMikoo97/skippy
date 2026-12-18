"""Offline checks for the performance comparison's plan, servers, parsing and report."""

import json
import os
import re
import struct
import sys
import time
import unittest
from pathlib import Path
from runpy import run_path
from tempfile import TemporaryDirectory
from unittest.mock import Mock, patch

from lib import performance_arms, performance_backends, performance_load, performance_plan, process_memory
from lib.gguf_header import trained_context
from lib.inference_checks import memory_figures
from lib.inference_nightly_metrics import contract
from lib.performance_arms import REQUIRED, capabilities, flag_arguments, may_reject, server_args
from lib.performance_load import (DATASETS, conversation_args, measurements, profile_args, rejection,
                                  request_rate, run_point)
from lib import performance_report
from lib.performance_report import markdown, summarize


class ScenarioTests(unittest.TestCase):
    def test_shipped_scenario_is_valid(self):
        shape = performance_plan.scenario()
        self.assertGreater(len(shape["servers"]), 1)

    def test_scenario_rejects_impossible_servers(self):
        shape = performance_plan.read_json(performance_plan.SCENARIO)
        server = shape["servers"][0]
        for change in ({"lanes": 0}, {"pool_tokens": 1024}):
            broken = json.loads(json.dumps(shape))
            broken["servers"][0].update(change)
            with patch.object(performance_plan, "read_json", return_value=broken):
                with self.assertRaises(ValueError):
                    performance_plan.scenario()
        for change in ({"concurrency": server["lanes"] + 1}, {"depth": shape["context_per_lane"]}):
            broken = json.loads(json.dumps(shape))
            broken["servers"][0]["points"][0].update(change)
            with patch.object(performance_plan, "read_json", return_value=broken):
                with self.assertRaises(ValueError):
                    performance_plan.scenario()

    def test_named_servers_keep_only_their_points(self):
        first = performance_plan.scenario()["servers"][0]
        shape = performance_plan.scenario([first["id"]])
        self.assertEqual(shape["servers"], [first])
        for names in ([], ["no-such-server"]):
            with self.assertRaises(ValueError):
                performance_plan.scenario(names)

    def test_a_variant_server_runs_only_when_named(self):
        variant = "lanes4-pool32k-prefill2048"
        self.assertNotIn(variant, [server["id"] for server in performance_plan.scenario()["servers"]])
        named = performance_plan.scenario(["lanes4-pool32k", variant])["servers"]
        self.assertEqual([server["id"] for server in named], ["lanes4-pool32k", variant])

    def test_a_rate_point_names_a_positive_rate_per_backend_and_runs_on_its_own_schedule(self):
        rated = "lanes4-pool32k-rate"
        point = performance_plan.scenario([rated])["servers"][0]["points"][0]
        args = profile_args("http://e", point, "m@r", "/t", 2, Path("/a"), request_rate(point, "metal"))
        self.assertEqual(args[args.index("--request-rate") + 1], str(point["request_rate"]["metal"]))
        self.assertEqual(args[args.index("--arrival-pattern") + 1], "poisson")
        self.assertNotIn("--request-rate", profile_args("http://e", point, "m@r", "/t", 2, Path("/a")))
        shape = performance_plan.read_json(performance_plan.SCENARIO)
        index = next(index for index, server in enumerate(shape["servers"]) if server["id"] == rated)
        for rate in ({}, {"metal": 0}, {"metal": "fast"}, {"space-heater": 1}, 0.2):
            broken = json.loads(json.dumps(shape))
            broken["servers"][index]["points"][0]["request_rate"] = rate
            with patch.object(performance_plan, "read_json", return_value=broken):
                with self.assertRaises(ValueError):
                    performance_plan.scenario([rated])

    def test_a_variant_cannot_set_what_the_harness_sets_or_nothing(self):
        shape = performance_plan.read_json(performance_plan.SCENARIO)
        for flags in ({}, {"debug": 1}, {"kv-pool-tokens": 4096}, {"Prefill Chunk": 1},
                      {"prefill-chunk-size": 0}, {"prefill-chunk-size": "two words"}, []):
            broken = json.loads(json.dumps(shape))
            broken["servers"][0]["skippy_flags"] = flags
            with patch.object(performance_plan, "read_json", return_value=broken):
                with self.assertRaises(ValueError):
                    performance_plan.scenario()


CONVERSATIONS = {"id": "lanes4-conversations", "lanes": 4, "pool_tokens": None, "context_per_lane": 16384,
                 "points": [{"id": "test-c1-agentx", "dataset": "agentx", "concurrency": 1, "duration_s": 600},
                            {"id": "test-c4-sharegpt", "dataset": "sharegpt", "concurrency": 4, "requests": 32}]}


def with_server(server):
    """The shipped scenario plus `server`, as `read_json` would return it."""
    shape = performance_plan.read_json(performance_plan.SCENARIO)
    shape["servers"].append(json.loads(json.dumps(server)))
    return shape


def gguf(path, *pairs):
    """A GGUF v3 header of (key, type, value) pairs and no tensors; arrays are (item type, values)."""
    def string(text):
        data = text.encode()
        return struct.pack("<Q", len(data)) + data

    def scalar(kind, value):
        return string(value) if kind == 8 else struct.pack("<I", value)

    body = b""
    for key, kind, value in pairs:
        body += string(key) + struct.pack("<I", kind)
        if kind == 9:
            item, values = value
            body += struct.pack("<IQ", item, len(values)) + b"".join(scalar(item, entry) for entry in values)
        else:
            body += scalar(kind, value)
    path.write_bytes(b"GGUF" + struct.pack("<IQQ", 3, 0, len(pairs)) + body)


class ConversationTests(unittest.TestCase):
    def test_the_trained_context_is_read_past_the_vocabulary_in_either_order(self):
        with TemporaryDirectory() as directory:
            path = Path(directory) / "m.gguf"
            gguf(path, ("general.architecture", 8, "llama"), ("tokenizer.ggml.tokens", 9, (8, ["a", "bc"])),
                 ("tokenizer.ggml.token_type", 9, (4, [1, 1])), ("llama.context_length", 4, 131072))
            self.assertEqual(trained_context(path), 131072)
            gguf(path, ("gemma3.context_length", 4, 32768), ("general.architecture", 8, "gemma3"))
            self.assertEqual(trained_context(path), 32768)
            for pairs in ([("general.architecture", 8, "llama"), ("gemma3.context_length", 4, 32768)],
                          [("llama.context_length", 4, 0), ("general.architecture", 8, "llama")]):
                gguf(path, *pairs)
                with self.assertRaises(ValueError):
                    trained_context(path)
            path.write_bytes(b"PK\x03\x04")
            with self.assertRaises(ValueError):
                trained_context(path)

    def test_a_model_is_served_no_more_context_than_it_was_trained_on(self):
        measure = run_path(str(Path(__file__).resolve().parents[1] / "inference-performance.py"))["measure"]
        built = {"label": "reference", "kind": "llama-server", "binary": "/b/llama-server"}
        server = {**CONVERSATIONS, "points": CONVERSATIONS["points"][:1]}
        inputs = {"repo": "org/m", "revision": "rev", "tokenizer_path": "/t", "trained_context": 12000}
        shape = {"context_per_lane": 8192, "warmup_requests": 2}
        start, load = Mock(return_value=Mock()), Mock(return_value=({"output_tok_s": 1.0}, None))
        with TemporaryDirectory() as directory, patch.dict(
                measure.__globals__, start=start, ready=Mock(), offload=Mock(), stop=Mock(), run_point=load):
            measure(built, "", "/m.gguf", inputs, "m", 0, server, shape, Path(directory))
            args = start.call_args.args[0]
            self.assertEqual((load.call_args.kwargs["context"], args[args.index("-c") + 1]), (12000, str(12000 * 4)))
            long = {"id": "lanes1-long", "lanes": 1, "pool_tokens": None, "points": [
                {"id": "c1-long", "concurrency": 1, "depth": 8000, "input_tokens": 64, "output_tokens": 64,
                 "requests": 1}]}
            with self.assertRaisesRegex(ValueError, "trained on 8000 tokens"):
                measure(built, "", "/m.gguf", {**inputs, "trained_context": 8000}, "m", 0, long, shape,
                        Path(directory))
            self.assertEqual(start.call_count, 1)

    def test_a_plan_refuses_a_replay_whose_shortest_conversation_the_model_cannot_hold(self):
        arm_list = performance_plan.arms("a" * 40, "b" * 40, None)
        agentx, sharegpt = ["lanes1-agentx-ctx64k"], ["lanes4-sharegpt"]
        for key in performance_plan.read_json(performance_plan.ROOT / "ci/inference-artifacts.json"):
            self.assertGreater(performance_plan.fixture(key)["trained_context"], 0)
        # gemma3-1b was trained on 32,768 tokens, AgentX's shortest conversation is 44,048
        with self.assertRaisesRegex(ValueError, "fewer than the shortest agentx conversation"):
            performance_plan.job_spec("d" * 40, arm_list, ["perf-gemma3-1b-q4"], 1, None, "x", servers=agentx)
        performance_plan.job_spec("d" * 40, arm_list, ["perf-gemma3-1b-q4"], 1, None, "x", servers=sharegpt)
        performance_plan.job_spec("d" * 40, arm_list, ["perf-falcon-h1-1-5b-q4"], 1, None, "x", servers=agentx)

    def test_gguf_context_length_separates_header_verification_from_trained_context(self):
        arm_list = performance_plan.arms("a" * 40, "b" * 40, None)
        falcon = performance_plan.fixture("perf-falcon-mamba-7b-q4")
        self.assertEqual((falcon["trained_context"], falcon["gguf_context_length"]), (8192, 1048576))
        with self.assertRaisesRegex(ValueError, "fewer than the shortest agentx conversation"):
            performance_plan.job_spec("d" * 40, arm_list, ["perf-falcon-mamba-7b-q4"], 1, None, "x",
                                      servers=["lanes1-agentx-ctx64k"])
        without_gguf_limit = {field: value for field, value in falcon.items() if field != "gguf_context_length"}
        with patch("lib.inference_nightly_metrics.fixture", side_effect=[falcon, without_gguf_limit]):
            self.assertEqual(contract("nightly", {"mode": "standalone"}, "perf-falcon-mamba-7b-q4"),
                             contract("nightly", {"mode": "standalone"}, "perf-falcon-mamba-7b-q4"))
        prepare_model = run_path(str(Path(__file__).resolve().parents[1] / "inference-performance.py"))["prepare_model"]
        with TemporaryDirectory() as directory:
            root = Path(directory)
            model_path = root / "m.gguf"
            (root / "performance.json").write_text(json.dumps({"host": {}, "models": {}}))
            backend = {**performance_backends.BACKENDS["metal"], "free_memory": lambda _: 10**12}
            with patch.dict(prepare_model.__globals__,
                            native_plan=lambda: {"backend": "metal", "models": ["perf-falcon-mamba-7b-q4", "qwen35-4b"]},
                            BACKENDS={"metal": backend}, admit_model=lambda *_: model_path,
                            tokenizer=lambda *_: root / "tok", MODELS=root / "models"), \
                    patch.dict("os.environ", JIANYANG_ARTIFACT_DIR=str(root)):
                gguf(model_path, ("general.architecture", 8, "mamba"), ("mamba.context_length", 4, 8192))
                with self.assertRaisesRegex(ValueError, "GGUF header says 8192 tokens, its pin says 1048576"):
                    prepare_model("perf-falcon-mamba-7b-q4")
                gguf(model_path, ("general.architecture", 8, "mamba"), ("mamba.context_length", 4, 1048576))
                prepare_model("perf-falcon-mamba-7b-q4")
                record = json.loads((root / "performance.json").read_text())
                self.assertEqual(record["models"]["perf-falcon-mamba-7b-q4"]["trained_context"], 8192)
                gguf(model_path, ("general.architecture", 8, "qwen35"), ("qwen35.context_length", 4, 131072))
                with self.assertRaisesRegex(ValueError, "GGUF header says 131072 tokens, its pin says 262144"):
                    prepare_model("qwen35-4b")
                gguf(model_path, ("general.architecture", 8, "qwen35"), ("qwen35.context_length", 4, 262144))
                prepare_model("qwen35-4b")

    def test_the_shipped_conversation_servers_run_only_when_named(self):
        shipped = performance_plan.read_json(performance_plan.SCENARIO)["servers"]
        replaying = [server["id"] for server in shipped if any("dataset" in point for point in server["points"])]
        self.assertFalse(set(replaying) & {server["id"] for server in performance_plan.scenario()["servers"]})
        named = performance_plan.scenario(replaying)["servers"]
        self.assertEqual({point["dataset"] for server in named for point in server["points"]}, set(DATASETS))
        self.assertEqual({server.get("skippy_flags", {}).get("batch-checkpoint-admission") for server in named},
                         {None, "grid", "branch"})

    def test_every_dataset_is_pinned_to_a_commit(self):
        for entry in DATASETS.values():
            corpus = performance_plan.read_json(performance_plan.ROOT / entry["corpus"])
            self.assertEqual(set(corpus), {"repo", "revision", "alias"})
            self.assertRegex(corpus["revision"], "^[0-9a-f]{40}$")

    def test_a_conversation_point_names_a_dataset_and_only_the_bound_it_runs_to(self):
        with patch.object(performance_plan, "read_json", return_value=with_server(CONVERSATIONS)):
            server, = performance_plan.scenario([CONVERSATIONS["id"]])["servers"]
        self.assertEqual(performance_plan.lane_context({"context_per_lane": 8192}, server), 16384)
        for change in ({"dataset": "wikipedia"}, {"dataset": ["agentx"]}, {"requests": 8}, {"duration_s": 59},
                       {"duration_s": 3601}, {"depth": 0}, {"concurrency": 5}):
            broken = json.loads(json.dumps(CONVERSATIONS))
            broken["points"][0].update(change)
            with patch.object(performance_plan, "read_json", return_value=with_server(broken)):
                with self.assertRaises(ValueError):
                    performance_plan.scenario([broken["id"]])

    def test_a_conversation_servers_pool_holds_a_full_lane_for_each_conversation_in_flight(self):
        reference = {"label": "reference", "kind": "llama-server", "binary": "/b/llama-server"}
        for pool in (16384 * 4, 16384 * 4 - 1):
            server = {**CONVERSATIONS, "pool_tokens": pool}
            with patch.object(performance_plan, "read_json", return_value=with_server(server)):
                if pool < 16384 * 4:
                    with self.assertRaises(ValueError):
                        performance_plan.scenario([server["id"]])
                    continue
                checked, = performance_plan.scenario([server["id"]])["servers"]
            # Fitted, a conversation's failed request is a fault on every arm.
            self.assertFalse(any(may_reject(reference, checked, point) for point in checked["points"]))

    def test_a_conversation_point_replays_its_dataset_instead_of_generated_prompts(self):
        agentx, sharegpt = CONVERSATIONS["points"]
        args = conversation_args("http://e", agentx, "m@r", "/t", 2, Path("/a"), 16384, {"alias": "traces"})
        self.assertEqual([args[args.index(flag) + 1] for flag in ("--scenario", "--public-dataset",
                                                                 "--max-context-length", "--benchmark-duration")],
                         ["inferencex-agentx-mvp", "traces", "16384", "600"])
        self.assertIn("--unsafe-override", args)
        full = conversation_args("http://e", {**agentx, "duration_s": 900}, "m@r", "/t", 2, Path("/a"), 16384,
                                 {"alias": "traces"})
        self.assertNotIn("--unsafe-override", full)
        chat = conversation_args("http://e", sharegpt, "m@r", "/t", 2, Path("/a"), 16384, {"alias": "sharegpt"})
        self.assertEqual([chat[chat.index(flag) + 1] for flag in ("--public-dataset", "--request-count",
                                                                 "--concurrency", "--extra-inputs")],
                         ["sharegpt", "32", "4", "ignore_eos:true"])
        self.assertFalse([arg for arg in chat if arg.startswith("--synthetic") or arg == "--scenario"])

    def test_a_warmup_of_zero_omits_the_warmup_flag_instead_of_passing_zero(self):
        # Aiperf rejects a zero warmup count and runs no warmup phase when the flag is
        # absent, so the restart points ask for their cold server by dropping the flag.
        sharegpt = {"id": "c1", "dataset": "sharegpt", "concurrency": 4, "requests": 8}
        chat = conversation_args("http://e", sharegpt, "m@r", "/t", 0, Path("/a"), 16384, {"alias": "sharegpt"})
        self.assertNotIn("--warmup-request-count", chat)
        warm = conversation_args("http://e", sharegpt, "m@r", "/t", 2, Path("/a"), 16384, {"alias": "sharegpt"})
        self.assertEqual(warm[warm.index("--warmup-request-count") + 1], "2")
        generated = {"id": "p1", "concurrency": 4, "depth": 2048, "input_tokens": 512,
                     "output_tokens": 128, "requests": 8}
        cold = profile_args("http://e", generated, "m@r", "/t", 0, Path("/a"))
        self.assertNotIn("--warmup-request-count", cold)
        heated = profile_args("http://e", generated, "m@r", "/t", 2, Path("/a"))
        self.assertEqual(heated[heated.index("--warmup-request-count") + 1], "2")
        # Every restart point in the shipped scenario asks for no warmup, so the flag is
        # what carries the restart's cold-server intent on every builder. The restart servers
        # are named-only variants scenario() filters out by default, so name every manifest
        # server to cover them, and resolve a point's warmup the way the runner does: an
        # omitted count falls back to the scenario default, which would heat a server the
        # restart meant cold.
        every = performance_plan.read_json(performance_plan.SCENARIO)["servers"]
        shaped = performance_plan.scenario([server["id"] for server in every])
        for server in shaped["servers"]:
            for point in server["points"]:
                if point.get("restart_before"):
                    self.assertEqual(point.get("warmup_requests", shaped["warmup_requests"]), 0)

    def test_a_conversation_point_checks_its_pin_before_and_after_even_when_aiperf_fails(self):
        from subprocess import CalledProcessError
        from tempfile import TemporaryDirectory
        agentx = CONVERSATIONS["points"][0]
        with TemporaryDirectory() as directory, patch("lib.performance_load.verify_corpus") as verify, \
                patch("lib.performance_load.command", side_effect=CalledProcessError(1, ["aiperf"])) as load:
            log = Path(directory) / "server.log"
            log.touch()
            with self.assertRaises(CalledProcessError):
                run_point("http://e", agentx, "m@r", "/t", 2, Path(directory) / "run" / agentx["id"],
                          may_reject=False, server_log=log, context=16384)
            self.assertTrue((Path(directory) / "run").is_dir())
        self.assertEqual([call.args[2] for call in verify.call_args_list],
                         ["test-c1-agentx-before", "test-c1-agentx-after"])
        self.assertIn("--max-context-length", load.call_args.args[0])

    def test_a_replaying_plan_is_bounded_by_its_time_and_estimates_it(self):
        arm_list = performance_plan.arms("a" * 40, "b" * 40, None)
        agentx = CONVERSATIONS["points"][0]
        # a lane long enough for AgentX's shortest conversation, as the shipped AgentX server's
        traces = {**CONVERSATIONS, "id": "lanes1-agentx", "lanes": 1, "context_per_lane": 65536, "points": [agentx]}
        with patch.object(performance_plan, "read_json", return_value=with_server(traces)):
            harness = performance_plan.job_spec("d" * 40, arm_list, ["qwen35-4b"], 3, None, "any",
                                                servers=[traces["id"]])["harness"]
        self.assertEqual((harness["trace"]["kind"], harness["duration_s"]), ("file", 600 * 3 * 2))
        self.assertNotIn("request_count", harness)
        generated = performance_plan.job_spec("d" * 40, arm_list, ["qwen35-4b"], 3, None, "any")["harness"]
        self.assertEqual(generated["trace"]["kind"], "synthetic")
        self.assertNotIn("duration_s", generated)
        self.assertAlmostEqual(performance_plan.measure_minutes(CONVERSATIONS, "metal"),
                               0.5 + (120 + 600 + 120 + 32 * 4) / 60)

    def test_case_only_ids_cannot_alias_on_apfs(self):
        for key in ("server", "point"):
            shape = performance_plan.read_json(performance_plan.SCENARIO)
            if key == "server":
                shape["servers"][1]["id"] = shape["servers"][0]["id"].upper()
            else:
                shape["servers"][1]["points"][0]["id"] = shape["servers"][0]["points"][0]["id"].upper()
            with self.subTest(key=key), patch.object(performance_plan, "read_json", return_value=shape):
                with self.assertRaisesRegex(ValueError, "duplicate"):
                    performance_plan.scenario()

    def test_evidence_ids_cannot_alias_or_escape_directories(self):
        for key in ("server", "point"):
            for invalid in ("./short", "../short", "a/b", "a\\b", ".", "..", "", 1):
                broken = performance_plan.read_json(performance_plan.SCENARIO)
                target = broken["servers"][0]
                if key == "point":
                    target = target["points"][0]
                target["id"] = invalid
                with self.subTest(key=key, invalid=invalid), patch.object(performance_plan, "read_json", return_value=broken):
                    with self.assertRaises(ValueError):
                        performance_plan.scenario()


class PlanTests(unittest.TestCase):
    candidate, baseline, pin = "a" * 40, "b" * 40, "c" * 40

    def test_arms_are_immutable_commits_and_reference_is_optional(self):
        labels = [arm["label"] for arm in performance_plan.arms(self.candidate, self.baseline, self.pin)]
        self.assertEqual(labels, ["candidate", "baseline", "reference"])
        same = performance_plan.arms(self.candidate, self.baseline, self.pin, self.pin)
        self.assertEqual([arm["label"] for arm in same], labels)
        moved = performance_plan.arms(self.candidate, self.baseline, self.pin, "d" * 40)
        self.assertEqual([(arm["label"], arm["sha"]) for arm in moved[2:]],
                         [("reference", self.pin), ("baseline-reference", "d" * 40)])
        with self.assertRaises(ValueError):
            performance_plan.arms(self.candidate, self.baseline, None, "d" * 40)
        self.assertEqual(len(performance_plan.arms(self.candidate, self.candidate, None)), 2)
        for bad in ("main", "a" * 39):
            with self.assertRaises(ValueError):
                performance_plan.arms(bad, self.baseline, None)

    def test_an_arm_can_be_an_open_pull_request_from_this_repository_only(self):
        self.assertEqual(performance_plan.pull_request_number("pr:130"), 130)
        for ref in ("main", "pr:0", "pr:x", "a" * 40):
            self.assertIsNone(performance_plan.pull_request_number(ref))
        repo = "Mesh-LLM/skippy"
        pull = {"number": 130, "state": "open", "head": {"sha": self.candidate, "repo": {"full_name": repo}}}
        self.assertEqual(performance_plan.pull_request_head(pull, repo), self.candidate)
        fork = {**pull, "head": {"sha": self.candidate, "repo": {"full_name": "someone/skippy"}}}
        for refused in ({**pull, "state": "closed"}, fork, {**pull, "head": {"sha": self.candidate, "repo": None}}):
            with self.assertRaises(ValueError):
                performance_plan.pull_request_head(refused, repo)

    def test_native_pr_admission_requires_collaborator_write_access(self):
        resolve = run_path(str(Path(__file__).resolve().parents[1] / "inference-performance.py"))["resolve"]
        pull = {"number": 130, "state": "open", "user": {"login": "author"},
                "head": {"sha": self.candidate, "repo": {"full_name": "Mesh-LLM/skippy"}}}
        for permission in ("read", "triage", "none", "write", "maintain", "admin"):
            calls = []
            def github(path):
                calls.append(path)
                return pull if path.endswith("/pulls/130") else {"permission": permission}
            with patch.dict(resolve.__globals__, github=github):
                if permission in {"write", "maintain", "admin"}:
                    self.assertEqual(resolve("pr:130"), (self.candidate, 130, None))
                else:
                    with self.assertRaisesRegex(ValueError, "collaborator"):
                        resolve("pr:130")
            self.assertEqual(calls[-1], "repos/Mesh-LLM/skippy/collaborators/author/permission")

    def test_an_arm_can_be_a_branch_of_this_repository(self):
        resolve = run_path(str(Path(__file__).resolve().parents[1] / "inference-performance.py"))["resolve"]
        calls = []
        def github(path):
            calls.append(path)
            return {"commit": {"sha": self.candidate}}
        with patch.dict(resolve.__globals__, github=github):
            self.assertEqual(resolve("branch:team/gen-ai"), (self.candidate, None, "team/gen-ai"))
        self.assertEqual(calls, ["repos/Mesh-LLM/skippy/branches/team%2Fgen-ai"])
        for ref in ("branch:", "branch:a b", "branches:x", "pr:130"):
            self.assertIsNone(performance_plan.branch_name(ref))

    def test_every_arm_leads_one_round(self):
        arm_list = performance_plan.arms(self.candidate, self.baseline, self.pin)
        firsts = [performance_plan.round_order(arm_list, index)[0]["label"] for index in range(3)]
        self.assertEqual(sorted(firsts), ["baseline", "candidate", "reference"])

    def test_without_a_baseline_a_plan_compares_servers_that_differ_only_in_flags(self):
        self.assertEqual([arm["label"] for arm in performance_plan.arms(self.candidate, None, self.pin)],
                         ["candidate", "reference"])
        with self.assertRaises(ValueError):
            performance_plan.arms(self.candidate, None, self.pin, "d" * 40)
        alone = performance_plan.arms(self.candidate, None, None)
        servers = ["lanes4-pool32k", "lanes4-pool32k-prefill2048"]
        self.assertEqual(performance_plan.comparison(alone, servers), "servers")
        self.assertEqual(performance_plan.comparison(performance_plan.arms(self.candidate, self.baseline, None), None),
                         "commits")
        spec = performance_plan.job_spec("d" * 40, alone, ["qwen35-4b"], 3, None, "any", servers=servers)
        self.assertEqual([line[line.index("just "):] for line in spec["runtime"]["command"].splitlines()
                          if "build-arm" in line], ["just inference-performance-build-arm candidate"])
        native_plan = run_path(str(Path(__file__).resolve().parents[1] / "inference-performance.py"))["native_plan"]
        plan = spec["runtime"]["env"]["SKIPPY_PERFORMANCE_PLAN"]
        with patch.dict(native_plan.__globals__, capture=lambda _: "d" * 40), \
                patch.dict("os.environ", SKIPPY_PERFORMANCE_PLAN=plan):
            self.assertEqual(native_plan(), json.loads(plan))
        for named in (None, ["lanes4-pool32k"], ["lanes4-pool32k", "lanes1-agentx-ctx64k"]):
            with self.assertRaises(ValueError):
                performance_plan.job_spec("d" * 40, alone, ["qwen35-4b"], 3, None, "any", servers=named)
        twin = {**performance_plan.scenario([servers[1]])["servers"][0], "id": "test-twin"}
        twin["points"] = [{**point, "id": "test-twin-" + point["id"]} for point in twin["points"]]
        # the same flags, and the same flags written as strings, are one setting to the launcher
        for flags in (twin["skippy_flags"], {name: str(value) for name, value in twin["skippy_flags"].items()}):
            with patch.object(performance_plan, "read_json", return_value=with_server({**twin, "skippy_flags": flags})):
                with self.assertRaises(ValueError):
                    performance_plan.comparison(alone, [servers[1], "test-twin"])

    def test_a_campaign_whose_timed_points_outlast_the_job_is_refused(self):
        arm_list = performance_plan.arms(self.candidate, self.baseline, self.pin)
        timed = ["lanes1-agentx-ctx64k", "lanes1-agentx-ctx64k-admission-grid"]
        spec = performance_plan.job_spec("d" * 40, arm_list, ["qwen35-4b"], 3, None, "any", servers=timed)
        self.assertEqual(spec["budget"]["max_duration_s"], performance_plan.JOB_SECONDS)
        with self.assertRaisesRegex(ValueError, "fewer rounds, arms, models or timed servers"):
            performance_plan.job_spec("d" * 40, arm_list, ["qwen35-4b"], 9, None, "any", servers=timed)

    def test_job_runs_every_arm_from_its_own_checkout_on_a_metal_host(self):
        arm_list = performance_plan.arms(self.candidate, self.baseline, self.pin)
        spec = performance_plan.job_spec("d" * 40, arm_list, ["qwen35-4b"], 3, "macstudio-2l0352", "m1")
        repos = spec["runtime"]["workspace"]["repos"]
        self.assertEqual([repo["path"] for repo in repos], ["harness", "candidate", "baseline", "reference"])
        self.assertEqual(repos[3]["url"], performance_plan.LLAMA)
        self.assertEqual(repos[3]["rev"], self.pin)
        target = spec["target"]
        self.assertEqual(target["nodes"], ["macstudio-2l0352"])
        self.assertEqual(target["selector"]["accelerator"]["backend"], "metal")
        self.assertGreaterEqual(target["selector"]["memory"]["system_gib"]["min"], 18)
        plan = json.loads(spec["runtime"]["env"]["SKIPPY_PERFORMANCE_PLAN"])
        self.assertEqual((plan["harness"], plan["rounds"], plan["arms"]), ("d" * 40, 3, arm_list))
        self.assertIs(plan["trace"], False)
        traced = performance_plan.job_spec("d" * 40, arm_list, ["qwen35-4b"], 3, None, "any", trace=True)
        self.assertIs(json.loads(traced["runtime"]["env"]["SKIPPY_PERFORMANCE_PLAN"])["trace"], True)
        with self.assertRaises(ValueError):
            performance_plan.job_spec("d" * 40, arm_list, ["qwen35-4b"], 3, None, "any", trace="true")
        self.assertNotIn("nodes", performance_plan.job_spec("d" * 40, arm_list, ["qwen35-4b"], 3, None, "any")["target"])
        with self.assertRaises(ValueError):
            performance_plan.job_spec("d" * 40, arm_list, ["qwen35-4b"], performance_plan.MAX_ROUNDS + 1, None, "x")

    def test_the_job_reports_progress_after_every_step_and_ends_at_100(self):
        arm_list = performance_plan.arms(self.candidate, self.baseline, self.pin)
        spec = performance_plan.job_spec("d" * 40, arm_list, ["qwen35-4b"], 3, None, "any", trace=True)
        self.assertNotIn("build", spec["runtime"]["workspace"])
        lines = spec["runtime"]["command"].splitlines()
        self.assertEqual(lines[0], "set -euo pipefail")
        self.assertEqual((lines[5], lines[-1]), ('progress 0 "starting"', 'progress 100 "done"'))
        steps = [line for line in lines if line.startswith(("just ", "ticked "))]
        reports = [line for line in lines if line.startswith("progress ")][1:-1]
        self.assertEqual(len(steps), len(reports))
        percents = [int(report.split()[1]) for report in reports]
        self.assertEqual(percents, sorted(percents))
        self.assertLess(percents[-1], 100)
        self.assertEqual([step[step.index("just "):] for step in steps[1:4]],
                         [f"just inference-performance-build-arm {arm}"
                          for arm in ("candidate", "baseline", "reference")])
        # a long step ticks between the percent before it and the one it reports
        for step, report in zip(steps, reports):
            if step.startswith("ticked "):
                start, end, minutes = map(int, step.split()[1:4])
                self.assertEqual((end, minutes >= performance_plan.TICK_MINUTES), (int(report.split()[1]), True))
                self.assertLess(start, end)
        self.assertTrue(steps[1].startswith("ticked "))
        measured = [step[step.index("just "):].split()[5] for step in steps if " measure " in step]
        per_round = len(measured) // 3
        # every arm leads one round
        self.assertEqual([measured[index * per_round] for index in range(3)],
                         ["candidate", "baseline", "reference"])

    def test_a_cuda_plan_targets_a_dgx_spark(self):
        arm_list = performance_plan.arms(self.candidate, self.baseline, self.pin)
        spec = performance_plan.job_spec("d" * 40, arm_list, ["qwen35-4b"], 3, "spark-000137", "sp",
                                         backend="cuda")
        selector = spec["target"]["selector"]
        self.assertEqual(selector["os"], {"family": "linux"})
        self.assertEqual(selector["arch"], {"in": ["aarch64"]})
        self.assertEqual(selector["accelerator"], {"backend": "cuda", "model": {"in": ["NVIDIA GB10"]}})
        self.assertIs(selector["memory"]["unified"], True)
        self.assertGreaterEqual(selector["memory"]["system_gib"]["min"], 18)
        self.assertEqual(spec["target"]["nodes"], ["spark-000137"])
        self.assertIn("Same-host CUDA comparison", spec["description"])
        self.assertEqual(json.loads(spec["runtime"]["env"]["SKIPPY_PERFORMANCE_PLAN"])["backend"], "cuda")

    def test_a_rate_point_is_refused_on_a_backend_it_has_no_rate_for(self):
        arm_list = performance_plan.arms(self.candidate, self.baseline, self.pin)
        with self.assertRaisesRegex(ValueError, "no request rate for the rocm backend"):
            performance_plan.job_spec("d" * 40, arm_list, ["qwen35-4b"], 3, "rocm-1", "r", backend="rocm",
                                      servers=["lanes4-pool32k-rate"])

    def test_an_unknown_backend_is_refused_at_plan_time(self):
        arm_list = performance_plan.arms(self.candidate, self.baseline, self.pin)
        with self.assertRaisesRegex(ValueError, "unknown backend"):
            performance_plan.job_spec("d" * 40, arm_list, ["qwen35-4b"], 3, None, "any",
                                      backend="space-heater")

    def test_a_cuda_x86_plan_targets_one_pinned_discrete_gpu(self):
        arm_list = performance_plan.arms(self.candidate, self.baseline, self.pin)
        with self.assertRaisesRegex(ValueError, "must name exactly one node"):
            performance_plan.job_spec("d" * 40, arm_list, ["qwen35-4b"], 3, None, "any",
                                      backend="cuda-x86")
        spec = performance_plan.job_spec("d" * 40, arm_list, ["qwen35-4b"], 3, "lab-a33338", "x",
                                         backend="cuda-x86")
        selector = spec["target"]["selector"]
        self.assertEqual(selector["os"], {"family": "linux"})
        self.assertEqual(selector["arch"], {"in": ["x86_64"]})
        self.assertEqual(selector["accelerator"], {"backend": "cuda"})
        self.assertIs(selector["memory"]["unified"], False)
        self.assertGreaterEqual(selector["memory"]["dedicated_vram_gib"]["min"], 9)
        self.assertEqual(spec["target"]["nodes"], ["lab-a33338"])
        self.assertEqual(spec["runtime"]["env"].get("CUDA_VISIBLE_DEVICES"), "0")

    def test_a_rocm_plan_targets_one_pinned_unified_host(self):
        arm_list = performance_plan.arms(self.candidate, self.baseline, self.pin)
        with self.assertRaisesRegex(ValueError, "must name exactly one node"):
            performance_plan.job_spec("d" * 40, arm_list, ["qwen35-4b"], 3, None, "any",
                                      backend="rocm")
        spec = performance_plan.job_spec("d" * 40, arm_list, ["qwen35-4b"], 3, "lab-003827", "r",
                                         backend="rocm")
        self.assertNotIn("selector", spec["target"])
        self.assertEqual(spec["target"]["nodes"], ["lab-003827"])
        self.assertEqual(spec["runtime"]["env"].get("HIP_VISIBLE_DEVICES"), "0")
        self.assertEqual(spec["runtime"]["env"].get("SKIPPY_AMDGPU_TARGETS"), "gfx1151")
        self.assertTrue(spec["runtime"]["env"].get("PATH", "").startswith("/opt/rocm/bin"))
        self.assertEqual(spec["runtime"]["env"].get("LD_LIBRARY_PATH"), "/opt/rocm/lib")

    def test_models_must_be_distinct_pinned_models(self):
        self.assertEqual(performance_plan.models(["qwen35-4b", "perf-falcon-mamba-7b-q4"]),
                         ["qwen35-4b", "perf-falcon-mamba-7b-q4"])
        with self.assertRaises(ValueError):
            performance_plan.models(["qwen35-4b", "qwen35-4b"])
        with self.assertRaises(ValueError):
            performance_plan.models(["llama-70b"])

    def test_aiperf_pin_matches_requirements_and_lockfile(self):
        in_text = (performance_plan.ROOT / "ci/aiperf-requirements.in").read_text(encoding="utf-8")
        lock_text = (performance_plan.ROOT / "ci/aiperf-requirements.lock").read_text(encoding="utf-8")
        self.assertIn(f"aiperf=={performance_load.AIPERF_VERSION}", in_text.splitlines())
        self.assertRegex(lock_text, rf"(?m)^aiperf=={re.escape(performance_load.AIPERF_VERSION)}\b")
        self.assertIn(f"aiperf=={performance_load.AIPERF_VERSION}", performance_load.AIPERF)
        arm_list = performance_plan.arms(self.candidate, self.baseline, self.pin)
        spec = performance_plan.job_spec("d" * 40, arm_list, ["qwen35-4b"], 3, None, "any")
        self.assertEqual(spec["harness"]["version"], f"aiperf-{performance_load.AIPERF_VERSION}")

    def test_metal_selector_includes_working_set_headroom(self):
        arm_list = performance_plan.arms(self.candidate, self.baseline, self.pin)
        mins = {
            model: performance_plan.job_spec("d" * 40, arm_list, [model], 3, None, "any")["target"]["selector"][
                "memory"]["system_gib"]["min"]
            for model in ("qwen35-4b", "qwen3-coder-30b-a3b", "qwen36-35b-a3b", "qwen38-flash-next")
        }
        self.assertGreater(mins["qwen35-4b"], 24)
        self.assertLessEqual(mins["qwen3-coder-30b-a3b"], 48)
        self.assertGreater(mins["qwen36-35b-a3b"], 48)
        self.assertLessEqual(mins["qwen38-flash-next"], 128)
        cuda_spec = performance_plan.job_spec("d" * 40, arm_list, ["qwen35-4b"], 3, None, "any", backend="cuda")
        self.assertEqual(cuda_spec["target"]["selector"]["memory"]["system_gib"]["min"], 19)

    def test_toolcheck_fails_before_builds_when_host_lacks_memory(self):
        perf = run_path(str(performance_plan.ROOT / "scripts/inference-performance.py"))
        plan = {
            "harness": "d" * 40,
            "backend": "metal",
            "arms": performance_plan.arms(self.candidate, self.baseline, self.pin),
            "models": ["qwen35-4b"],
            "rounds": 3,
            "trace": False,
        }
        fake_metal = {
            **performance_backends.BACKENDS["metal"],
            "tool_check": lambda: None,
            "facts": lambda: {"chip": "Apple M6", "metal_working_set_bytes": 16 * 1024**3},
            "free_memory": lambda host: 10 * 1024**3,
        }
        with patch.dict("os.environ", SKIPPY_PERFORMANCE_PLAN=json.dumps(plan)), \
                patch.dict(perf["native_plan"].__globals__, capture=lambda _: "d" * 40), \
                patch.dict(perf["BACKENDS"], {"metal": fake_metal}):
            with self.assertRaisesRegex(ValueError, "insufficient metal free memory for weights and reserve"):
                perf["toolcheck"]()


class CleanupTests(unittest.TestCase):
    def test_all_jobs_are_attempted_despite_individual_cancel_failures(self):
        from tempfile import TemporaryDirectory
        cancel = run_path(str(Path(__file__).resolve().parents[1] / "inference-performance.py"))["cancel"]
        with TemporaryDirectory() as directory:
            ledger = Path(directory) / "jobs.json"
            ledger.write_text(json.dumps(["job_1", "job_2", "job_3"]))
            pilot = Mock()
            pilot.api.side_effect = [RuntimeError("GET failed"), {"status": "running"},
                                     RuntimeError("POST failed"), {"status": "queued"}, {}]
            with self.assertRaisesRegex(RuntimeError, "job_1.*job_2"):
                cancel(pilot, ledger)
            self.assertEqual(pilot.api.call_args.args, ("POST", "/v1/jobs/job_3/cancel"))

    def test_dispatch_retains_original_error_when_cleanup_fails(self):
        from tempfile import TemporaryDirectory
        dispatch = run_path(str(Path(__file__).resolve().parents[1] / "inference-performance.py"))["dispatch"]
        with TemporaryDirectory() as directory:
            evidence = Path(directory)
            (evidence / "plan.json").write_text(json.dumps({"jobs": [{"spec": {}, "label": "test"}]}))
            pilot = Mock()
            pilot.api.side_effect = RuntimeError("original dispatch failure")
            with patch.dict(dispatch.__globals__, Pilot=lambda: pilot,
                            cancel=Mock(side_effect=RuntimeError("cleanup failure"))), patch("sys.stderr") as stderr:
                with self.assertRaisesRegex(RuntimeError, "original dispatch failure"):
                    dispatch(evidence)
                self.assertIn("cleanup failure", "".join(str(call) for call in stderr.write.call_args_list))


class ServerTests(unittest.TestCase):
    skippy = {"label": "baseline", "kind": "skippy", "binary": "/b/skippy"}
    server = {"id": "lanes4-pool16k", "lanes": 4, "pool_tokens": 16384}

    def test_an_older_skippy_runs_without_settings_it_lacks_and_says_so(self):
        help_text = " ".join(REQUIRED) + "  --generation-concurrency <N>\n  --adaptive-generation-concurrency\n"
        args, applied, missing = server_args(self.skippy, help_text, "/m.gguf", "org/m@rev", 8192, self.server)
        self.assertIn("--generation-concurrency", args)
        self.assertEqual(applied["generation_concurrency"], 4)
        self.assertEqual(missing, ["--speculative-strategy", "--kv-pool-tokens", "--debug"])

    def test_a_servers_log_gives_what_it_allocated_beyond_its_weights(self):
        lines = ["llama_kv_cache: size = 1536.00 MiB ( 65536 cells,  24 layers,  2/1 seqs), K (f16):  768.00 MiB",
                 "llama_kv_cache: size =  256.00 MiB (  4096 cells,  20 layers,  2/1 seqs), K (f16):  128.00 MiB",
                 "llama_memory_recurrent: size =  437.91 MiB (     6 cells,  24 layers,  2 seqs  0 rs_seq)",
                 "sched_reserve:      CUDA0 compute buffer size =   208.52 MiB",
                 "sched_reserve:  CUDA_Host compute buffer size =    80.52 MiB",
                 "sched_reserve:      CUDA0 compute buffer size =   190.00 MiB"]
        with TemporaryDirectory() as directory:
            log = Path(directory) / "server.log"
            log.write_text("".join(json.dumps({"data": {"message": line + "\n"}, "type": "native_log"}) + "\n"
                                   for line in lines), encoding="utf-8")
            figures = memory_figures(log, ("CUDA",))
        mib = 1024 ** 2
        self.assertEqual(figures, {"kv_caches": [{"bytes": 1536 * mib, "cells": 65536},
                                                 {"bytes": 256 * mib, "cells": 4096}],
                                   "recurrent": [{"bytes": round(437.91 * mib), "cells": 6}],
                                   "compute_bytes": round(208.52 * mib)})

    def test_measured_servers_run_at_debug_verbosity_for_offload_evidence(self):
        help_text = (" ".join(REQUIRED) + " --debug --generation-concurrency <N>"
                     " --speculative-strategy <S> --kv-pool-tokens <N>\n")
        args, applied, missing = server_args(self.skippy, help_text, "/m.gguf", "org/m@rev", 8192, self.server)
        self.assertEqual(args.count("--debug"), 1)
        self.assertNotIn("None", args)
        self.assertIs(applied["debug"], True)
        self.assertEqual(missing, [])

    def test_required_options_are_probed_before_any_measured_round(self):
        for missing in REQUIRED:
            help_text = " ".join(flag for flag in REQUIRED if flag != missing)
            with patch("lib.performance_arms.command", return_value=help_text):
                with self.assertRaisesRegex(ValueError, "unsupported.*" + missing):
                    capabilities(self.skippy)
            with self.assertRaisesRegex(ValueError, "unsupported"):
                server_args(self.skippy, help_text, "/m.gguf", "org/m@rev", 8192, self.server)

    def test_a_variant_passes_its_flags_to_skippy_only_and_needs_them(self):
        variant = dict(self.server, id="v", skippy_flags={"prefill-chunk-size": 2048, "microbatch-size": 2048})
        help_text = " ".join(REQUIRED) + " --prefill-chunk-size <N> --microbatch-size <VALUE>\n"
        args, applied, _ = server_args(self.skippy, help_text, "/m.gguf", "org/m@rev", 8192, variant)
        self.assertEqual(args[args.index("--prefill-chunk-size") + 1], "2048")
        self.assertEqual(args[args.index("--microbatch-size") + 1], "2048")
        self.assertEqual(applied["microbatch_size"], 2048)
        reference = {"label": "reference", "kind": "llama-server", "binary": "/b/llama-server"}
        args, _, _ = server_args(reference, "", "/m.gguf", "org/m@rev", 8192, variant)
        self.assertNotIn("--prefill-chunk-size", args)
        with self.assertRaisesRegex(ValueError, "unsupported.*--microbatch-size"):
            server_args(self.skippy, " ".join(REQUIRED) + " --prefill-chunk-size <N>", "/m.gguf",
                        "org/m@rev", 8192, variant)

    def test_a_variant_attaches_a_switchs_value_to_its_flag(self):
        # Skippy's `--flag[=<VALUE>]` switches refuse a loose value: clap reports it as an
        # unexpected argument, and the server exits before its first request.
        variant = dict(self.server, id="v", skippy_flags={
            "kv-cache-disk": "auto", "prefix-cache-flush-on-shutdown": "false"})
        help_text = (" ".join(REQUIRED) + " --kv-cache-disk <KV_CACHE_DISK>"
                     " --prefix-cache-flush-on-shutdown[=<VALUE>]\n")
        args, applied, missing = server_args(self.skippy, help_text, "/m.gguf", "org/m@rev", 8192, variant)
        self.assertEqual(args[args.index("--kv-cache-disk") + 1], "auto")
        self.assertIn("--prefix-cache-flush-on-shutdown=false", args)
        self.assertNotIn("false", args)
        self.assertEqual(applied, {"ctx_size": 8192, "kv_cache_disk": "auto",
                                   "prefix_cache_flush_on_shutdown": "false"})
        self.assertEqual(missing, ["--generation-concurrency", "--speculative-strategy", "--kv-pool-tokens",
                                   "--debug"])
        self.assertEqual(flag_arguments("--prefix-cache-flush-on-shutdown", "true"),
                         ["--prefix-cache-flush-on-shutdown=true"])
        self.assertEqual(flag_arguments("--prefix-cache-flush-budget", "1GiB"),
                         ["--prefix-cache-flush-budget", "1GiB"])
        self.assertEqual(flag_arguments("--prefill-chunk-size", 2048), ["--prefill-chunk-size", "2048"])

    def test_reference_optional_flags_are_probed_and_omissions_recorded(self):
        built = {"label": "reference", "kind": "llama-server", "binary": "/b/llama-server"}
        for help_text in ("", "-kvu", "--alias", "-kvu --alias"):
            args, _, missing = server_args(built, help_text, "/m.gguf", "org/m@rev", 8192, self.server)
            for flag in ("-kvu", "--alias"):
                self.assertEqual(flag in args, flag in help_text)
                self.assertEqual(flag in missing, flag not in help_text)

    def test_llama_server_gets_the_same_cells(self):
        built = {"label": "reference", "kind": "llama-server", "binary": "/b/llama-server"}
        args, applied, _ = server_args(built, "", "/m.gguf", "org/m@rev", 8192, self.server)
        self.assertEqual(args[args.index("-c") + 1], "16384")
        unpooled = dict(self.server, pool_tokens=None)
        _, applied, _ = server_args(built, "", "/m.gguf", "org/m@rev", 8192, unpooled)
        self.assertEqual(applied["total_context"], 4 * 8192)

    def test_llama_server_starts_at_trace_verbosity_and_records_it(self):
        built = {"label": "reference", "kind": "llama-server", "binary": "/b/llama-server"}
        args, applied, _ = server_args(built, "", "/m.gguf", "org/m@rev", 8192, self.server)
        self.assertEqual(args[args.index("-lv") + 1], "4")
        self.assertEqual(applied["log_verbosity"], 4)

    def test_only_llama_server_may_reject_a_point_and_only_past_its_pool(self):
        reference = {"label": "reference", "kind": "llama-server", "binary": "/b/llama-server"}
        cells = [(server, point) for server in performance_plan.scenario()["servers"]
                 for point in server["points"]]
        self.assertEqual([point["id"] for server, point in cells if may_reject(reference, server, point)],
                         ["c16-depth4096", "c4-depth4096-pool16k"])
        self.assertFalse(any(may_reject(self.skippy, server, point) for server, point in cells))


class BackendTests(unittest.TestCase):
    """The backend table drives every arm's build; one entry changes no other entry's commands."""
    skippy = {"label": "candidate", "kind": "skippy", "sha": "a" * 40, "path": "candidate"}
    reference = {"label": "reference", "kind": "llama-server", "sha": "c" * 40, "path": "reference"}

    def build(self, arm, backend):
        calls = []
        with TemporaryDirectory() as directory:
            with patch("lib.performance_arms.checkout", return_value=Path(directory)), \
                 patch("lib.performance_arms.command",
                       side_effect=lambda args, **kwargs: calls.append((args, kwargs)) or None), \
                 patch("lib.performance_arms.toolkit_overrides", return_value={"CUDACXX": "/c/bin/nvcc"}), \
                 patch("lib.performance_arms.digest", return_value="0" * 64):
                built = performance_arms.build(arm, Path(directory) / "build.log", backend)
        return calls, built

    def test_the_cuda_entry_builds_both_arms_for_a_gb10(self):
        calls, _ = self.build(self.skippy, "cuda")
        just, cargo = calls[0], calls[1]
        self.assertEqual(just[0][:2], ["just", "llama-build"])
        self.assertEqual((just[1]["overrides"]["LLAMA_STAGE_BACKEND"], just[1]["overrides"]["LLAMA_STAGE_LINK_MODE"],
                          just[1]["overrides"]["LLAMA_STAGE_CUDA_ARCHITECTURES"]), ("cuda", "static", "121"))
        self.assertEqual(cargo[0][:3], ["cargo", "build", "--locked"])
        self.assertEqual(cargo[1]["overrides"], just[1]["overrides"])
        calls, _ = self.build(self.reference, "cuda")
        configure, make = calls[0], calls[1]
        self.assertIn("-DGGML_CUDA=ON", configure[0])
        self.assertIn("-DCMAKE_CUDA_ARCHITECTURES=121", configure[0])
        self.assertNotIn("-DGGML_METAL=ON", configure[0])
        self.assertEqual(configure[1]["overrides"], {"CUDACXX": "/c/bin/nvcc"})
        self.assertEqual(make[1]["overrides"], {"CUDACXX": "/c/bin/nvcc"})

    def test_the_metal_entry_builds_the_reference_without_a_toolkit_environment(self):
        calls, _ = self.build(self.reference, "metal")
        self.assertIn("-DGGML_METAL=ON", calls[0][0])
        self.assertNotIn("-DGGML_CUDA=ON", calls[0][0])
        self.assertIsNone(calls[0][1]["overrides"])

    def test_the_cuda_x86_entry_builds_for_the_hosts_own_architecture(self):
        calls = []
        with patch("lib.performance_backends.cuda_x86_architecture", return_value="89"):
            with TemporaryDirectory() as directory:
                with patch("lib.performance_arms.checkout", return_value=Path(directory)), \
                     patch("lib.performance_arms.command",
                           side_effect=lambda args, **kwargs: calls.append((args, kwargs)) or None), \
                     patch("lib.performance_arms.toolkit_overrides",
                           return_value={"CUDACXX": "/c/bin/nvcc"}), \
                     patch("lib.performance_arms.digest", return_value="0" * 64):
                    built = performance_arms.build(self.skippy, Path(directory) / "b.log", "cuda-x86")
                    self.assertEqual(calls[0][1]["overrides"]["LLAMA_STAGE_CUDA_ARCHITECTURES"], "89")
                    self.assertEqual(built["gpu_architecture"], "89")
                    del calls[:]
                    built = performance_arms.build(self.reference, Path(directory) / "r.log", "cuda-x86")
            self.assertIn("-DCMAKE_CUDA_ARCHITECTURES=89", calls[0][0])
            self.assertEqual(built["gpu_architecture"], "89")

    def test_cuda_x86_admission_takes_the_lesser_of_gpu0_free_vram_and_host_memory(self):
        meminfo = "MemAvailable: 2097152 kB\n"
        # what was free at the job's start is not what each model is admitted against
        started = {"gpu_memory_free_bytes": 12 * 1024**3}
        for free_mib, expected in (("10240", 2 * 1024**3), ("1024", 1 * 1024**3)):
            with patch("lib.performance_backends.Path") as path, \
                    patch("lib.performance_backends.capture", return_value=free_mib + "\n") as capture:
                path.return_value.read_text.return_value = meminfo
                self.assertEqual(performance_backends.cuda_x86_free(started), expected)
            self.assertIn("--query-gpu=memory.free", capture.call_args[0][0])

    def test_the_rocm_entry_builds_both_arms_for_the_pinned_gfx_target(self):
        calls = []
        with TemporaryDirectory() as directory:
            with patch("lib.performance_arms.checkout", return_value=Path(directory)), \
                 patch("lib.performance_arms.command",
                       side_effect=lambda args, **kwargs: calls.append((args, kwargs)) or None), \
                 patch("lib.performance_arms.digest", return_value="0" * 64):
                built = performance_arms.build(self.skippy, Path(directory) / "b.log", "rocm")
                self.assertEqual(calls[0][1]["overrides"]["LLAMA_STAGE_BACKEND"], "rocm")
                self.assertEqual(calls[0][1]["overrides"]["LLAMA_STAGE_AMDGPU_TARGETS"], "gfx1151")
                self.assertEqual(built["gpu_architecture"], "gfx1151")
                del calls[:]
                performance_arms.build(self.reference, Path(directory) / "r.log", "rocm")
        self.assertIn("-DGGML_HIP=ON", calls[0][0])
        self.assertIn("-DAMDGPU_TARGETS=gfx1151", calls[0][0])
        self.assertNotIn("-DGGML_CUDA=ON", calls[0][0])

    def test_rocm_admission_takes_the_lesser_of_memory_and_free_vram_plus_gtt(self):
        gib = 1024**3
        # rocm-smi's CSV, read now rather than at the job's start: 80 GiB of VRAM and 60 of GTT are free
        csv = ("device,VRAM Total Memory (B),VRAM Total Used Memory (B),GTT Total Memory (B),"
               f"GTT Total Used Memory (B)\ncard0,{90 * gib},{10 * gib},{80 * gib},{20 * gib}\n")
        started = {"vram_total_bytes": 90 * gib, "vram_used_bytes": 85 * gib,
                   "gtt_total_bytes": 80 * gib, "gtt_used_bytes": 75 * gib}
        with patch("lib.performance_backends.capture", return_value=csv):
            self.assertEqual(performance_backends.rocm_memory(), (90 * gib, 10 * gib, 80 * gib, 20 * gib, 1))
            for meminfo, expected in (("MemAvailable: 104857600 kB\n", 100 * gib),
                                      ("MemAvailable: 209715200 kB\n", 140 * gib)):
                with patch("lib.performance_backends.Path") as path:
                    path.return_value.read_text.return_value = meminfo
                    self.assertEqual(performance_backends.rocm_free(started), expected)

    def test_the_rocm_preflight_requires_the_memory_tool_the_job_reads(self):
        with patch("lib.performance_backends.capture"), \
                patch("lib.performance_backends.shutil.which", side_effect=lambda tool: tool == "amd-smi"):
            with self.assertRaisesRegex(ValueError, "rocm-smi"):
                performance_backends.rocm_tool_check()

    def test_the_workflow_offers_every_backend_in_the_table_and_passes_it_to_admit(self):
        workflow = (Path(__file__).resolve().parents[2]
                    / ".github/workflows/inference-performance.yml").read_text(encoding="utf-8")
        offered = re.search(r"\n      backend:\n(?:        .*\n)*?        options: \[([^\]]+)\]", workflow)[1]
        self.assertEqual(sorted(name.strip() for name in offered.split(",")), sorted(performance_backends.BACKENDS))
        for line in ("BACKEND: ${{ inputs.backend }}", "SERVERS: ${{ inputs.servers }}"):
            self.assertIn(line, workflow)


class RejectionTests(unittest.TestCase):
    point = {"id": "c4-depth4096-pool16k", "concurrency": 4, "depth": 4096, "input_tokens": 512,
             "output_tokens": 128, "requests": 4}
    refused = {"code": 500, "type": "Internal Server Error", "message": "Context size has been exceeded."}
    # what llama-server logs sending for each request its pool turns away
    full = "Context size has been exceeded."
    summary = {"request_count": {"avg": 4}, "request_error_rate": {"avg": 0}, "error_summary": [],
               "is_complete": True, "output_token_throughput": {"avg": 120.5}}

    def write(self, directory, failed=(), served=0, cut_short=0, warmup_cut_short=0):
        """AIPerf's per-request export: two warmup requests, then the measured ones."""
        def request(phase, error, metrics):
            return {"metadata": {"benchmark_phase": phase}, "error": error, "metrics": metrics}

        whole = {"output_sequence_length": {"value": 128, "unit": "tokens"}}
        partial = {"request_latency": {"value": 9.5, "unit": "ms"}}
        records = ([request("warmup", None, whole)] * (2 - warmup_cut_short)
                   + [request("warmup", None, partial)] * warmup_cut_short
                   + [request("profiling", error, {}) for error in failed]
                   + [request("profiling", None, whole)] * served
                   + [request("profiling", None, partial)] * cut_short)
        (Path(directory) / "profile_export.jsonl").write_text(
            "".join(json.dumps(record) + "\n" for record in records), encoding="utf-8")

    def drive(self, directory, may_reject, sent=(), fails=False, point=None):
        """run_point with AIPerf faked: the server logs sending `sent` while the point runs, and
        AIPerf exits non-zero, with no summary export, when every measured request failed."""
        from subprocess import CalledProcessError
        log = Path(directory) / "server.log"
        # an earlier point's error, which is not this point's answer
        log.write_text("0.01.000.000 E srv    send_error: task id = 0, error: Loading model\n", encoding="utf-8")

        def load(*_, **__):
            with log.open("a", encoding="utf-8") as stream:
                stream.writelines(f"0.47.014.510 E srv    send_error: task id = {task}, error: {text}\n"
                                  for task, text in enumerate(sent, 1))
            if fails:
                raise CalledProcessError(1, ["aiperf"])

        with patch("lib.performance_load.command", side_effect=load):
            return run_point("http://127.0.0.1:9337", point or self.point, "org/m@rev", "/t", 2, Path(directory),
                             may_reject=may_reject, server_log=log, context=8192)

    def test_rejection_counts_failed_and_cut_short_requests_among_the_measured_ones(self):
        from tempfile import TemporaryDirectory
        other = dict(self.refused, code=503)
        with TemporaryDirectory() as directory:
            self.write(directory, failed=[self.refused, other, self.refused], cut_short=1)
            self.assertEqual(rejection(Path(directory), 4, [self.full] * 4), {
                "requests": 4, "failed": 3, "cut_short": 1,
                "errors": [{"error_details": self.refused, "count": 2}, {"error_details": other, "count": 1}]})
            # A load run that broke off before every request is not the server's answer.
            self.assertIsNone(rejection(Path(directory), 5, [self.full] * 4))
        with TemporaryDirectory() as directory:
            self.assertIsNone(rejection(Path(directory), 4, []))
            self.write(directory, served=4)
            self.assertIsNone(rejection(Path(directory), 4, []))

    def test_only_a_full_pool_counts_as_a_rejection_and_any_other_error_fails_the_point(self):
        from tempfile import TemporaryDirectory
        empty_stream = {"code": None, "type": "InvalidInferenceResultError",
                        "message": "Invalid inference result: No responses with actual content were received"}
        unrelated = {"code": 503, "type": "Service Unavailable", "message": "Loading model"}
        with TemporaryDirectory() as directory:
            self.write(directory, failed=[self.refused, empty_stream], served=2)
            self.assertEqual(rejection(Path(directory), 4, [self.full] * 2)["failed"], 2)
        with TemporaryDirectory() as directory:
            self.write(directory, failed=[self.refused, unrelated], served=2)
            with self.assertRaisesRegex(ValueError, "1 of 4 requests failed with errors that are not a full KV pool"):
                rejection(Path(directory), 4, [self.full] * 2)

    def test_every_request_failed_or_cut_short_needs_the_server_to_have_logged_a_full_pool(self):
        from tempfile import TemporaryDirectory
        # AIPerf keeps no reason for a stream the server ended part-way; the server's own log does.
        with TemporaryDirectory() as directory:
            self.write(directory, served=3, cut_short=1)
            self.assertEqual(rejection(Path(directory), 4, [self.full])["cut_short"], 1)
            # A refusal beyond the requests that ended, a warmup one's or another's, stands in for none.
            for sent in ([], [self.full] * 2):
                with self.subTest(refusals=len(sent)), \
                        self.assertRaisesRegex(ValueError, f"the server logged {len(sent)} refusals"):
                    rejection(Path(directory), 4, sent)
            with self.assertRaisesRegex(ValueError, "the server sent errors that are not a full KV pool"):
                rejection(Path(directory), 4, [self.full, "Invalid input batch."])
        with TemporaryDirectory() as directory:
            self.write(directory, served=3, cut_short=1, warmup_cut_short=1)
            with self.assertRaisesRegex(ValueError, "a warmup request failed or was cut short as well"):
                rejection(Path(directory), 4, [self.full] * 2)

    def test_a_point_the_server_may_reject_keeps_what_it_rejected_in_place_of_metrics(self):
        from subprocess import CalledProcessError
        from tempfile import TemporaryDirectory
        with TemporaryDirectory() as directory:
            self.write(directory, failed=[self.refused] * 4)
            metrics, rejected = self.drive(directory, may_reject=True, sent=[self.full] * 4, fails=True)
            self.assertEqual((metrics["output_tok_s"], set(metrics.values())), (None, {None}))
            self.assertEqual((rejected["failed"], rejected["cut_short"]), (4, 0))
            with self.assertRaises(CalledProcessError):
                self.drive(directory, may_reject=False, fails=True)
        with TemporaryDirectory() as directory:
            self.write(directory, failed=[self.refused], served=2, cut_short=1)
            (Path(directory) / "profile_export_aiperf.json").write_text(json.dumps(self.summary))
            self.assertEqual(self.drive(directory, may_reject=True, sent=[self.full] * 2)[1]["cut_short"], 1)

    def test_a_point_the_server_served_is_measured_and_a_broken_load_run_still_fails(self):
        from subprocess import CalledProcessError
        from tempfile import TemporaryDirectory
        with TemporaryDirectory() as directory:
            self.write(directory, served=4)
            (Path(directory) / "profile_export_aiperf.json").write_text(json.dumps(self.summary))
            metrics, rejected = self.drive(directory, may_reject=True)
            self.assertEqual((metrics["output_tok_s"], rejected), (120.5, None))
            with self.assertRaises(CalledProcessError):
                self.drive(directory, may_reject=True, fails=True)

    def test_a_server_that_may_not_reject_fails_a_point_it_cut_short(self):
        from tempfile import TemporaryDirectory
        with TemporaryDirectory() as directory:
            self.write(directory, served=3, cut_short=1)
            (Path(directory) / "profile_export_aiperf.json").write_text(json.dumps(self.summary))
            # No refusal is logged for the stream: only a server that may reject is asked for one.
            with self.assertRaisesRegex(ValueError, "cut 1 of 4 streams short"):
                self.drive(directory, may_reject=False)
            self.assertEqual(self.drive(directory, may_reject=True, sent=[self.full])[1]["cut_short"], 1)

    def test_fixed_count_point_fails_closed_when_per_request_export_is_missing_ambiguous_or_short(self):
        from tempfile import TemporaryDirectory
        # Missing profile_export.jsonl
        with TemporaryDirectory() as directory:
            (Path(directory) / "profile_export_aiperf.json").write_text(json.dumps(self.summary))
            for may_reject in (False, True):
                with self.subTest(case="missing", may_reject=may_reject), \
                        self.assertRaisesRegex(ValueError, "expected 1 profile_export.jsonl.*found 0"):
                    self.drive(directory, may_reject=may_reject)
        # Ambiguous (two profile_export.jsonl files)
        with TemporaryDirectory() as directory:
            self.write(directory, served=4)
            extra = Path(directory) / "sub"
            extra.mkdir()
            (extra / "profile_export.jsonl").write_text(
                (Path(directory) / "profile_export.jsonl").read_text())
            (Path(directory) / "profile_export_aiperf.json").write_text(json.dumps(self.summary))
            with self.assertRaisesRegex(ValueError, "expected 1 profile_export.jsonl.*found 2"):
                self.drive(directory, may_reject=False)
        # Short profiling record list (3 of 4)
        with TemporaryDirectory() as directory:
            self.write(directory, served=3)
            (Path(directory) / "profile_export_aiperf.json").write_text(json.dumps(self.summary))
            for may_reject in (False, True):
                with self.subTest(case="short", may_reject=may_reject), \
                        self.assertRaisesRegex(ValueError, "recorded 3 of 4 profiling requests"):
                    self.drive(directory, may_reject=may_reject)

    def test_a_point_that_runs_for_a_time_is_measured_without_a_request_count(self):
        from tempfile import TemporaryDirectory
        # AgentX has no request count for its export to be held to, so its streams are not checked.
        with TemporaryDirectory() as directory, patch("lib.performance_load.verify_corpus"):
            (Path(directory) / "profile_export_aiperf.json").write_text(json.dumps(self.summary))
            metrics, rejected = self.drive(directory, may_reject=False, point=CONVERSATIONS["points"][0])
            self.assertEqual((metrics["output_tok_s"], rejected), (120.5, None))

    def test_a_rejected_point_is_a_sample_only_while_its_server_stays_up(self):
        from tempfile import TemporaryDirectory
        measure = run_path(str(Path(__file__).resolve().parents[1] / "inference-performance.py"))["measure"]
        built = {"label": "reference", "kind": "llama-server", "binary": "/b/llama-server"}
        server = {"id": "lanes4-pool16k", "lanes": 4, "pool_tokens": 16384, "points": [self.point]}
        inputs = {"repo": "org/m", "revision": "rev", "tokenizer_path": "/t", "trained_context": 32768}
        shape = {"context_per_lane": 8192, "warmup_requests": 2}
        rejected = {"requests": 4, "failed": 4, "cut_short": 0, "errors": []}
        process, load = Mock(), Mock(return_value=({"output_tok_s": None}, rejected))
        with TemporaryDirectory() as directory, patch.dict(
                measure.__globals__, start=Mock(return_value=process), ready=Mock(), offload=Mock(),
                stop=Mock(), run_point=load):
            process.poll.return_value = None
            sample, = measure(built, "", "/m.gguf", inputs, "m", 0, server, shape, Path(directory))
            self.assertEqual((sample["rejected"], sample["metrics"]), (rejected, {"output_tok_s": None}))
            self.assertTrue(load.call_args.kwargs["may_reject"])
            self.assertEqual(load.call_args.kwargs["server_log"].suffix, ".log")
            process.poll.return_value = 1
            with self.assertRaisesRegex(RuntimeError, "exited while it was rejecting"):
                measure(built, "", "/m.gguf", inputs, "m", 0, server, shape, Path(directory))


class ReportTests(unittest.TestCase):
    record = {"started_at": "2026-11-21T10:00:00Z", "arms": [{"label": "candidate", "sha": "a" * 40}]}

    def export(self, **overrides):
        value = {"request_count": {"avg": 16}, "request_error_rate": {"avg": 0}, "error_summary": [],
                 "is_complete": True, "output_token_throughput": {"avg": 120.5},
                 "time_to_first_token": {"p50": 80, "p95": 95}}
        value.update(overrides)
        return value

    def test_measurements_reject_failed_requests_and_keep_missing_metrics_null(self):
        metrics = measurements(self.export())
        self.assertEqual(metrics["output_tok_s"], 120.5)
        self.assertIsNone(metrics["itl_ms_p50"])
        with self.assertRaises(ValueError):
            measurements(self.export(request_error_rate={"avg": 0.25}))

    def test_medians_spreads_and_verdicts(self):
        def sample(arm, value):
            return {"model": "m", "server": "s", "point": "p", "arm": arm, "metrics": {"output_tok_s": value},
                    "rejected": None}

        rows = summarize([sample("baseline", v) for v in (100, 102, 98)]
                         + [sample("candidate", v) for v in (120, 118, 121)])
        delta = rows[0]["candidate_vs_baseline"]
        self.assertAlmostEqual(delta["percent"], 20.0)
        self.assertFalse(delta["ranges_overlap"])
        self.assertIn("+20.00% · Improved", markdown("t", "h", rows, self.record))
        close = summarize([sample("baseline", v) for v in (100, 110)] + [sample("candidate", v) for v in (105, 108)])
        self.assertIn("round ranges overlap", markdown("t", "h", close, self.record))
        self.assertNotIn("llama.cpp change", markdown("t", "h", rows, self.record))

    def test_a_server_comparison_measures_each_server_against_the_first_named(self):
        servers = ["lanes4-pool32k-prefill2048", "lanes4-pool32k"]
        shape = performance_plan.scenario(servers)
        points = {server["id"]: server["points"][0]["id"] for server in shape["servers"]}
        rows = summarize([{"model": "m", "server": server, "point": points[server], "arm": "candidate",
                           "metrics": {"output_tok_s": value}, "rejected": None}
                          for server, values in ((servers[0], (100, 102, 98)), (servers[1], (120, 118, 121)))
                          for value in values])
        performance_report.against_control(rows, shape, servers)
        control, other = sorted(rows, key=lambda row: row["server"] != servers[0])
        self.assertEqual(performance_report.verdict(control), "Control")
        self.assertAlmostEqual(other["candidate_vs_control"]["percent"], 20.0)
        report = markdown("t", "h", rows, self.record)
        self.assertIn("+20.00% · Improved", report)
        self.assertIn("compared with lanes4-pool32k-prefill2048, the first named", report)
        # the variant's chart draws the control it is compared with beside it
        self.assertIn('x-axis ["lanes4-pool32k-prefill2048 (control)", "Candidate"]', report)

    def test_a_moved_pin_says_whether_llama_cpp_moved_too(self):
        def sample(arm, value):
            return {"model": "m", "server": "s", "point": "p", "arm": arm, "metrics": {"output_tok_s": value},
                    "rejected": None}

        rows = summarize([sample(arm, v) for arm, values in (("baseline", (100, 101, 99)),
                                                            ("candidate", (90, 91, 89)),
                                                            ("baseline-reference", (200, 201, 199)),
                                                            ("reference", (180, 181, 179)))
                          for v in values])
        self.assertAlmostEqual(rows[0]["reference_vs_baseline_reference"]["percent"], -10.0)
        report = markdown("t", "h", rows, self.record)
        self.assertIn("| Baseline reference | Change | llama.cpp change |", report)
        self.assertIn("-10.00% · Regressed", performance_report.llama_change(rows[0]))

    def test_one_percent_rule_keeps_range_uncertainty_and_actual_p50_labels(self):
        def row(metric, candidate):
            return summarize([{"model": "m", "server": "s", "point": "p", "arm": arm,
                               "metrics": {metric: value}, "rejected": None}
                              for arm, values in (("baseline", (90, 100, 110)),
                                                  ("candidate", (candidate - 10, candidate, candidate + 10)))
                              for value in values])[0]
        for metric, within, improved, regressed in (("output_tok_s", 101, 102, 98),
                                                   ("ttft_ms_p50", 99, 98, 102)):
            for value, expected in ((within, "Within tolerance"), (improved, "Improved"), (regressed, "Regressed")):
                result = performance_report.verdict(row(metric, value))
                self.assertIn(expected, result)
                self.assertIn("round ranges overlap", result)
        report_rows = [row("ttft_ms_p50", 102), row("output_tok_s", 102)]
        extra = {**report_rows[0], "server": "s2", "point": "p2"}
        extra["arms"] = {**extra["arms"], "reference": {"median": 70, "min": 70, "max": 70, "n": 3}}
        report = markdown("t", "Apple M1 Ultra", [*report_rows, extra], self.record)
        for text in ("2 regressions", "1 improvements", "Tolerance: ±1%", "Time to first token (p50)",
                     "m · s2 · p2", "Apple M1 Ultra", "Reference", "```mermaid", "## Latest numbers"):
            self.assertIn(text, report)
        for text in ("p95", "Two trials", "One Spark", "Performance over time", "M3 Ultra"):
            self.assertNotIn(text, report)
        self.assertEqual(report.count("xychart-beta"), 3)
        self.assertIn('bar [100.00000000, 102.00000000, 70.00000000]', report)
        with self.assertRaises(ValueError):
            summarize([{"model": "m", "server": "s", "point": "p", "arm": "candidate",
                        "metrics": {"output_tok_s": float("nan")}, "rejected": None}])

    def test_rejected_rounds_are_counted_beside_the_arms_that_measured_the_point(self):
        rejected = {"requests": 16, "failed": 14, "cut_short": 2, "errors": []}

        def sample(arm, value, rejected=None):
            return {"model": "m", "server": "s", "point": "p", "arm": arm, "metrics": {"output_tok_s": value},
                    "rejected": rejected}

        rows = summarize([sample("baseline", v) for v in (100, 102, 98)]
                         + [sample("candidate", v) for v in (120, 118, 121)]
                         + [sample("reference", None, rejected)] * 3)
        self.assertEqual((rows[0]["rejected"], sorted(rows[0]["arms"])),
                         ({"reference": 3}, ["baseline", "candidate"]))
        self.assertIn("| rejected (n=3) |", markdown("t", "h", rows, self.record))
        self.assertEqual(performance_report.cell({"median": 70, "min": 68, "max": 72, "n": 2}, 1),
                         "70.0 (68.0–72.0, n=2); rejected n=1")
        self.assertEqual(performance_report.cell(None, 0), "—")

    def test_collecting_keeps_the_runs_logs_and_aiperf_exports_with_the_evidence(self):
        keep_logs = run_path(str(Path(__file__).resolve().parents[1] / "inference-performance.py"))["keep_logs"]
        names = (("log", "job.log"), ("log", "build-candidate.log"), ("log", "m-r1-candidate-s.log"),
                 ("raw", "aiperf.tar.gz"), ("raw", "performance.json"))
        pilot, fetched = Mock(), []
        pilot.api.return_value = {"artifacts": [{"key": f"p/j/r/{kind}/{name}"} for kind, name in names]}
        with TemporaryDirectory() as directory:
            def download(_pilot, _run, name, path):
                fetched.append((name, str(path.relative_to(directory))))
            with patch.dict(keep_logs.__globals__, download=download):
                keep_logs(pilot, "run_1", "spark", Path(directory))
        pilot.api.assert_called_once_with("GET", "/v1/artifacts/run_1")
        self.assertEqual(fetched, [("build-candidate.log", "spark-logs/build-candidate.log"),
                                   ("m-r1-candidate-s.log", "spark-logs/m-r1-candidate-s.log"),
                                   ("aiperf.tar.gz", "spark-aiperf.tar.gz")])

    def test_different_applied_settings_keep_measurements_without_health_verdict(self):
        samples = [{"model": "m", "server": "s", "point": "p", "arm": arm,
                    "metrics": {"output_tok_s": value}, "applied": applied, "unsupported": missing}
                   for arm, value, applied, missing in (
                       ("baseline", 100, {}, ["--kv-pool-tokens"]),
                       ("candidate", 120, {"kv_pool_tokens": 16384}, []))]
        result = summarize(samples)
        self.assertEqual(set(result[0]["arms"]), {"baseline", "candidate"})
        self.assertIsNone(result[0]["candidate_vs_baseline"])
        report = markdown("test", "Mac", result, self.record)
        self.assertIn("Different settings", report)
        self.assertIn("0 improvements", report)
        self.assertIn("100.0 (", report)
        self.assertIn("120.0 (", report)

    def test_stored_rows_carry_their_arm_point_and_host_but_not_the_trace_pass(self):
        shape = performance_plan.scenario()
        server = shape["servers"][0]
        point = server["points"][0]
        measured = {"model": "qwen35-4b", "round": 2, "arm": "baseline", "server": server["id"],
                    "point": point["id"], "applied": {}, "unsupported": [],
                    "metrics": {"output_tok_s": 99.5, "ttft_ms_p50": None}, "rejected": None}
        record = {"harness": "d" * 40, "scenario_sha256": "e" * 64, "started_at": "2026-11-21T10:00:00+00:00",
                  "host": {"chip": "Apple M1 Ultra", "node": "n1"},
                  "arms": [{"label": "baseline", "kind": "skippy", "sha": "b" * 40, "binary_sha256": "f" * 64},
                           {"label": "candidate", "kind": "skippy", "sha": "a" * 40, "binary_sha256": "f" * 64}],
                  "models": {"qwen35-4b": {"revision": "r1", "trained_context": 262144}},
                  "samples": [measured, {**measured, "arm": "candidate"}],
                  "diagnostic": {"samples": [{**measured, "round": None}]}}
        row, pulled = performance_report.rows(record, shape, {"b" * 40: "2026-11-20T10:16:30Z"}, "job_1",
                                              {"candidate": 130, "baseline": None})
        branched, _ = performance_report.rows(record, shape, {}, "job_1", {"candidate": None, "baseline": None},
                                              {"baseline": "team/gen-ai", "candidate": None})
        self.assertEqual((branched["on_main"], branched["branch"], branched["pull_request"]),
                         (False, "team/gen-ai", None))
        self.assertEqual((row["sha"], row["committed_at"], row["round"]), ("b" * 40, "2026-11-20T10:16:30Z", 2))
        self.assertEqual((row["on_main"], row["pull_request"], row["branch"]), (True, None, None))
        self.assertEqual((pulled["sha"], pulled["on_main"], pulled["pull_request"]), ("a" * 40, False, 130))
        self.assertEqual((row["lanes"], row["concurrency"], row["depth"]),
                         (server["lanes"], point["concurrency"], point["depth"]))
        self.assertEqual((row["output_tok_s"], row["ttft_ms_p50"], row["chip"]), (99.5, None, "Apple M1 Ultra"))
        self.assertIsNone(row["rejected"])
        json.dumps(row)
        rejected = {"requests": 8, "failed": 8, "cut_short": 0, "errors": []}
        record["samples"] = [{**measured, "metrics": {"output_tok_s": None}, "rejected": rejected}]
        stored, = performance_report.rows(record, shape, {}, "job_1", {})
        self.assertEqual((stored["output_tok_s"], json.loads(stored["rejected"])), (None, rejected))
        self.assertEqual((stored["dataset"], stored["duration_s"], stored["context_per_lane"]),
                         (None, None, shape["context_per_lane"]))

    def test_a_conversation_row_names_its_dataset_and_has_no_generated_shape(self):
        shape = {**performance_plan.scenario(), "servers": [CONVERSATIONS]}
        sample = {"model": "qwen35-4b", "round": 1, "arm": "candidate", "server": CONVERSATIONS["id"],
                  "point": "test-c1-agentx", "applied": {}, "unsupported": [], "metrics": {"output_tok_s": 40.0},
                  "rejected": None}
        record = {"harness": "d" * 40, "scenario_sha256": "e" * 64, "host": {"backend": "metal"},
                  "arms": [{"label": "candidate", "kind": "skippy", "sha": "a" * 40, "binary_sha256": "f" * 64}],
                  "models": {"qwen35-4b": {"revision": "r1", "trained_context": 12000}}, "samples": [sample]}
        row, = performance_report.rows(record, shape, {}, "job_1", {})
        # served at the 12,000 tokens the model was trained on, not the server's 16,384
        self.assertEqual((row["schema_version"], row["dataset"], row["duration_s"], row["context_per_lane"]),
                         (3, "agentx", 600, 12000))
        self.assertEqual((row["depth"], row["input_tokens"], row["requests"], row["request_rate"]),
                         (None, None, None, None))


class CacheRunnerTests(unittest.TestCase):
    def test_kv_cache_disk_dir_is_owned_by_harness_and_rejected_in_skippy_flags(self):
        with self.assertRaisesRegex(ValueError, "--kv-cache-disk-dir"):
            performance_plan.skippy_flags({"id": "bad", "skippy_flags": {"kv-cache-disk-dir": "cache"}})
        built = {"label": "candidate", "kind": "skippy", "binary": "/bin/skippy"}
        help_text = ("--startup-timeout-secs --bind-addr --model-id --ctx-size --n-gpu-layers "
                     "--model-path --generation-concurrency --speculative-strategy --debug --kv-cache-disk-dir")
        server = {"id": "s", "lanes": 1, "pool_tokens": None, "points": []}
        args, _, _ = server_args(built, help_text, Path("/m.gguf"), "org/m@r", 8192, server,
                                 kv_cache_dir=Path("/tmp/isolated-kv"))
        self.assertIn("--kv-cache-disk-dir", args)
        self.assertEqual(args[args.index("--kv-cache-disk-dir") + 1], "/tmp/isolated-kv")

    def test_prefix_pool_size_and_cache_bust_wire_into_aiperf_args_and_validate(self):
        gen = {"id": "p1", "concurrency": 8, "depth": 2048, "input_tokens": 512, "output_tokens": 128,
               "requests": 32, "prefix_pool_size": 12}
        performance_plan.generated_point(gen, 8192)
        args = profile_args("http://127.0.0.1:9337", gen, "m@r", "/t", 2, Path("/tmp/out"))
        self.assertEqual(args[args.index("--prefix-prompt-pool-size") + 1], "12")
        with self.assertRaisesRegex(ValueError, "depth > 0"):
            performance_plan.generated_point({**gen, "depth": 0}, 8192)

        conv = {"id": "p2", "dataset": "agentx", "concurrency": 4, "duration_s": 600, "cache_bust": "none"}
        performance_plan.conversation_point(conv, 65536, None)
        cargs = conversation_args("http://127.0.0.1:9337", conv, "m@r", "/t", 2, Path("/tmp/out"),
                                  65536, {"alias": "semianalysis_cc_traces_weka_062126_256k"})
        self.assertNotIn("--cache-bust", cargs)
        with self.assertRaisesRegex(ValueError, "cache_bust"):
            performance_plan.conversation_point(
                {"id": "p2", "dataset": "sharegpt", "concurrency": 4, "requests": 8, "cache_bust": "none"},
                8192, None)
        with self.assertRaisesRegex(ValueError, "restart_before"):
            performance_plan.generated_point({**gen, "restart_before": True}, 8192, index=0)

    def test_measure_isolates_kv_cache_dir_and_preserves_it_across_restart_before(self):
        script = run_path(str(Path(__file__).resolve().parents[1] / "inference-performance.py"))
        measure_fn = script["measure"]
        starts, warmups, dirs_seen = [], [], []

        class FakeProc:
            def poll(self):
                return None

        def fake_start(args, overrides, **kwargs):
            starts.append((list(args), dict(overrides or {})))
            dirs_seen.append((overrides or {}).get("SKIPPY_KV_CACHE_DISK_DIR"))
            return FakeProc()

        def fake_run_point(endpoint, point, coordinate, tokenizer_path, warmup, directory, **kwargs):
            warmups.append((point["id"], warmup))
            return {"output_tok_s": 50.0}, None

        with TemporaryDirectory() as tmp:
            work = Path(tmp) / "work"
            out = Path(tmp) / "out"
            out.mkdir()
            built = {"label": "candidate", "kind": "skippy", "binary": "/bin/skippy"}
            help_text = ("--startup-timeout-secs --bind-addr --model-id --ctx-size --n-gpu-layers "
                         "--model-path --generation-concurrency --speculative-strategy --debug "
                         "--kv-pool-tokens --kv-cache-disk-dir")
            server = {
                "id": "l3-test", "lanes": 4, "pool_tokens": 32768,
                "points": [
                    {"id": "fill", "concurrency": 4, "depth": 4096, "input_tokens": 512,
                     "output_tokens": 128, "requests": 8, "prefix_pool_size": 4},
                    {"id": "replay", "concurrency": 4, "depth": 4096, "input_tokens": 512,
                     "output_tokens": 128, "requests": 8, "prefix_pool_size": 4,
                     "restart_before": True, "warmup_requests": 0},
                ],
            }
            shape = {"context_per_lane": 8192, "warmup_requests": 2, "servers": [server]}
            inputs = {"repo": "org/m", "revision": "r1", "trained_context": 32768, "tokenizer_path": "/t"}
            with patch.dict(measure_fn.__globals__, WORK=work, start=fake_start, stop=lambda p: None,
                            ready=lambda p, s: None, offload=lambda l, p: None,
                            memory_figures=lambda l, p: {}, run_point=fake_run_point):
                samples = measure_fn(built, help_text, Path("/m.gguf"), inputs, "qwen35-4b", 0,
                                     server, shape, out)
            self.assertEqual(len(samples), 2)
            self.assertEqual(len(starts), 2)
            self.assertIsNotNone(dirs_seen[0])
            self.assertEqual(dirs_seen[0], dirs_seen[1])
            self.assertEqual(warmups, [("fill", 2), ("replay", 0)])
            self.assertFalse(Path(dirs_seen[0]).exists())

    def test_post_pr34_server_groups_validate_as_single_build_server_comparisons(self):
        alone = performance_plan.arms("a" * 40, None, None)
        groups = [
            ["lanes1-agentx-ctx64k-disk-off", "lanes1-agentx-ctx64k-disk-auto"],
            ["lanes4-pool32k-l3-disk-off", "lanes4-pool32k-l3-disk-auto"],
            ["lanes4-agentx-shared-disk-off", "lanes4-agentx-shared-disk-auto"],
            ["lanes4-pool32k-l3-disk-auto", "lanes4-pool32k-l3-disk-model-budget"],
            ["lanes4-pool32k-l3-disk-auto-flush-off", "lanes4-pool32k-l3-disk-auto"],
            ["lanes4-sharegpt-disk-auto", "lanes4-sharegpt-turn-end"],
            ["lanes4-sharegpt-turn-end", "lanes4-sharegpt-turn-end-delta-off"],
        ]
        for group in groups:
            self.assertEqual(performance_plan.comparison(alone, group), "servers", group)
        # Default unnamed campaign remains untouched (all new servers are named-only).
        default_ids = {s["id"] for s in performance_plan.scenario()["servers"]}
        for group in groups:
            for server_id in group:
                self.assertNotIn(server_id, default_ids)


class SplitFormationTests(unittest.TestCase):
    def test_split_pairs_validates_distinct_leader_worker_pairs(self):
        self.assertEqual(
            performance_plan.split_pairs(["spark-1:spark-2", "spark-3:spark-4"]),
            [("spark-1", "spark-2"), ("spark-3", "spark-4")],
        )
        for bad in ([], ["spark-1"], ["spark-1:spark-1"], ["spark-1:spark-2", "spark-2:spark-3"]):
            with self.assertRaises(ValueError):
                performance_plan.split_pairs(bad)

    def test_formation_spec_builds_jy_lab_formation_and_refuses_reference_or_metal(self):
        from lib import performance_arms
        skippy_arms = performance_plan.arms("a" * 40, "b" * 40, None)
        spec = performance_plan.formation_spec(
            "d" * 40, skippy_arms, ["qwen36-35b-a3b"], 2, ("spark-1", "spark-2"),
            "spark-1-spark-2", backend="cuda", servers=["lanes1"],
        )
        self.assertEqual(spec["executor"], "lab")
        self.assertNotIn("target", spec)
        self.assertEqual(spec["roles"], [
            {"name": "leader", "count": 1, "nodes": ["spark-1"]},
            {"name": "worker", "count": 1, "nodes": ["spark-2"]},
        ])
        self.assertEqual(spec["rendezvous"], {"mode": "peers", "leader_role": "leader", "leader_port": 9400})
        self.assertEqual(spec["on_member_failure"], "teardown")
        embedded = json.loads(spec["runtime"]["env"]["SKIPPY_PERFORMANCE_PLAN"])
        self.assertTrue(embedded["split"])
        with self.assertRaisesRegex(ValueError, "cuda"):
            performance_plan.formation_spec("d" * 40, skippy_arms, ["qwen35-4b"], 1,
                                            ("m1", "m2"), "m1-m2", backend="metal")
        with_ref = performance_plan.arms("a" * 40, "b" * 40, "c" * 40)
        with self.assertRaisesRegex(ValueError, "Skippy arms only"):
            performance_plan.formation_spec("d" * 40, with_ref, ["qwen35-4b"], 1,
                                            ("spark-1", "spark-2"), "spark-1-spark-2", backend="cuda")
        help_text = ("--startup-timeout-secs --config --stage-transport --worker-only "
                     "--generation-concurrency --speculative-strategy --kv-pool-tokens --debug --kv-cache-disk-dir")
        built = {"label": "candidate", "kind": "skippy", "binary": "/bin/skippy"}
        server = {"id": "s", "lanes": 4, "pool_tokens": 32768, "points": []}
        largs, _, _ = performance_arms.split_server_args(built, help_text, Path("/stage-0.json"), server,
                                                         worker=False, kv_cache_dir=Path("/tmp/kv"))
        wargs, _, _ = performance_arms.split_server_args(built, help_text, Path("/stage-1.json"), server,
                                                         worker=True, kv_cache_dir=Path("/tmp/kv"))
        self.assertNotIn("--worker-only", largs)
        self.assertIn("--worker-only", wargs)
        self.assertIn("--generation-concurrency", largs)
        self.assertNotIn("--generation-concurrency", wargs)
        self.assertIn("--speculative-strategy", largs)
        self.assertNotIn("--speculative-strategy", wargs)
        self.assertIn("--kv-cache-disk-dir", wargs)

    def test_measure_split_drives_leader_and_worker_across_restart_segments_on_same_kv_dir(self):
        from lib import performance_split
        peers = json.dumps([
            {"rank": 0, "role": "leader", "node": "spark-1", "host": "10.0.0.1"},
            {"rank": 1, "role": "worker", "node": "spark-2", "host": "10.0.0.2"},
        ])
        help_text = ("--startup-timeout-secs --config --stage-transport --worker-only "
                     "--generation-concurrency --speculative-strategy --kv-pool-tokens --debug --kv-cache-disk-dir")
        built = {"label": "candidate", "kind": "skippy", "binary": "/bin/skippy"}
        server = {
            "id": "l3-split", "lanes": 4, "pool_tokens": 32768,
            "points": [
                {"id": "fill", "concurrency": 4, "depth": 4096, "input_tokens": 512,
                 "output_tokens": 128, "requests": 8, "prefix_pool_size": 4},
                {"id": "replay", "concurrency": 4, "depth": 4096, "input_tokens": 512,
                 "output_tokens": 128, "requests": 8, "prefix_pool_size": 4,
                 "restart_before": True, "warmup_requests": 0},
            ],
        }
        shape = {"context_per_lane": 8192, "warmup_requests": 2, "servers": [server]}
        inputs = {"repo": "org/m", "revision": "r1", "trained_context": 32768, "tokenizer_path": "/t"}

        class FakeProc:
            def poll(self):
                return None

        for role in ("leader", "worker"):
            step_ids, dirs_seen, actions = [], [], []

            class FakePeer:
                host = "10.0.0.1" if role == "leader" else "10.0.0.2"

                def __init__(self, step_id):
                    self.step_id = step_id
                    self.phase = "starting"

                def __enter__(self):
                    step_ids.append(self.step_id)
                    return self

                def __exit__(self, *_a):
                    pass

                def await_peer(self, phase=None, process=None, **kw):
                    actions.append(("await", phase))

                def worker_ready(self, proc, stage):
                    actions.append(("worker_ready", stage["bind_addr"]))

                def complete(self, proc):
                    actions.append(("complete",))

                def acknowledge(self):
                    actions.append(("ack",))

                def save(self, out):
                    actions.append(("save",))

            def fake_plan(binary, model, coord, ctx, plan_dir, worker, lanes=1):
                plan_dir.mkdir(parents=True, exist_ok=True)
                stage = plan_dir / ("stage-1.json" if worker else "stage-0.json")
                stage.write_text(json.dumps({"bind_addr": "10.0.0.2:9401"}), encoding="utf-8")
                return stage, "e" * 64

            def fake_start(args, overrides, **kw):
                dirs_seen.append(overrides["SKIPPY_KV_CACHE_DISK_DIR"])
                return FakeProc()

            with TemporaryDirectory() as tmp, \
                    patch.dict("os.environ", JIANYANG_ROLE=role, JIANYANG_PEERS=peers), \
                    patch.object(performance_split.PeerControl, "from_environment",
                                 side_effect=lambda sha, key, sid: FakePeer(sid)), \
                    patch.object(performance_split, "prepare_split_plan", side_effect=fake_plan), \
                    patch.object(performance_split, "port_available", lambda h, p: None), \
                    patch.object(performance_split, "start", side_effect=fake_start), \
                    patch.object(performance_split, "stop", lambda p: None), \
                    patch.object(performance_split, "offload", lambda l, p: None), \
                    patch.object(performance_split, "memory_figures", lambda l, p: {}), \
                    patch.object(performance_split, "run_point",
                                 lambda *a, **kw: ({"output_tok_s": 42.0}, None)):
                work = Path(tmp) / "work"
                out = Path(tmp) / "out"
                out.mkdir()
                samples = performance_split.measure_split(
                    built, help_text, Path("/m.gguf"), inputs, "qwen36-35b-a3b", 0,
                    server, shape, out, work=work, harness_sha="a" * 40, ready_fn=lambda p, s: None)
                self.assertEqual(step_ids, ["qwen36-35b-a3b-r1-candidate-l3-split-s0",
                                            "qwen36-35b-a3b-r1-candidate-l3-split-s1"])
                self.assertEqual(len(dirs_seen), 2)
                self.assertEqual(dirs_seen[0], dirs_seen[1])
                self.assertFalse(Path(dirs_seen[0]).exists())
                if role == "leader":
                    self.assertEqual(len(samples), 2)
                    self.assertTrue(all(s["split_admissions_sha256"] == "e" * 64 for s in samples))
                    self.assertIsNone(samples[0]["restart"])
                    self.assertIn("stop_s", samples[1]["restart"])
                    self.assertIn("ready_s", samples[1]["restart"])
                    self.assertGreaterEqual(samples[1]["restart"]["stop_s"], 0.0)
                    self.assertGreaterEqual(samples[1]["restart"]["ready_s"], 0.0)
                    self.assertIn(("complete",), actions)
                else:
                    self.assertEqual(samples, [])
                    self.assertIn(("ack",), actions)

    def test_prepare_split_plan_passes_lanes_and_leaves_output_dir_uncreated(self):
        from lib import performance_split
        peers = json.dumps([
            {"rank": 0, "role": "leader", "node": "spark-1", "host": "10.0.0.1"},
            {"rank": 1, "role": "worker", "node": "spark-2", "host": "10.0.0.2"},
        ])
        seen = {}

        def fake_command(argv, **_kw):
            out_dir = Path(argv[argv.index("--output-dir") + 1])
            seen["argv"] = argv
            seen["parent_exists"] = out_dir.parent.is_dir()
            seen["dir_exists_before"] = out_dir.exists()
            out_dir.mkdir()
            (out_dir / "admissions.json").write_text(json.dumps({"stages": []}), encoding="utf-8")

        with TemporaryDirectory() as tmp, \
                patch.dict("os.environ", JIANYANG_PEERS=peers), \
                patch.object(performance_split, "command", side_effect=fake_command), \
                patch.object(performance_split, "split_admissions_digest", return_value="d" * 64):
            plan_dir = Path(tmp) / "split" / "step-0"
            stage, digest = performance_split.prepare_split_plan(
                "/bin/skippy", "/m.gguf", "org/m@r1", 8192, plan_dir, False, lanes=4)
        self.assertTrue(seen["parent_exists"])
        self.assertFalse(seen["dir_exists_before"])
        self.assertEqual(seen["argv"][seen["argv"].index("--lanes") + 1], "4")
        self.assertEqual((stage, digest), (plan_dir / "stage-0.json", "d" * 64))

    def test_measure_split_diagnostic_failure_releases_worker_even_if_leader_exited(self):
        from lib import performance_split
        peers = json.dumps([
            {"rank": 0, "role": "leader", "node": "spark-1", "host": "10.0.0.1"},
            {"rank": 1, "role": "worker", "node": "spark-2", "host": "10.0.0.2"},
        ])
        help_text = ("--startup-timeout-secs --config --stage-transport --worker-only "
                     "--generation-concurrency --speculative-strategy --kv-pool-tokens --debug")
        built = {"label": "candidate", "kind": "skippy", "binary": "/bin/skippy"}
        server = {"id": "l3-split", "lanes": 4, "pool_tokens": 32768,
                  "points": [{"id": "fill", "concurrency": 4, "depth": 4096, "input_tokens": 512,
                              "output_tokens": 128, "requests": 8},
                             {"id": "replay", "concurrency": 4, "depth": 4096, "input_tokens": 512,
                              "output_tokens": 128, "requests": 8, "restart_before": True}]}
        shape = {"context_per_lane": 8192, "warmup_requests": 0, "servers": [server]}
        inputs = {"repo": "org/m", "revision": "r1", "trained_context": 32768, "tokenizer_path": "/t"}

        class ExitedLeader:
            def poll(self):
                return 1

        class LiveWorker:
            def poll(self):
                return None

        for role in ("leader", "worker"):
            calls = []

            class FakePeer:
                host = "10.0.0.1" if role == "leader" else "10.0.0.2"
                peer_phase = "aborted"

                def __enter__(self):
                    return self

                def __exit__(self, *_a):
                    pass

                def await_peer(self, phase=None, process=None, **kw):
                    calls.append(("await", phase))

                def worker_ready(self, proc, stage):
                    calls.append(("worker_ready",))

                def complete(self, proc=None, **kw):
                    calls.append(("complete", proc, kw.get("phase")))

                def acknowledge(self):
                    calls.append(("ack",))

                def save(self, out):
                    calls.append(("save",))

            def fake_plan(_b, _m, _c, _ctx, plan_dir, worker, lanes=1):
                plan_dir.mkdir(parents=True, exist_ok=True)
                stage = plan_dir / ("stage-1.json" if worker else "stage-0.json")
                stage.write_text(json.dumps({"bind_addr": "10.0.0.2:9401"}), encoding="utf-8")
                return stage, "e" * 64

            with TemporaryDirectory() as tmp, \
                    patch.dict("os.environ", JIANYANG_ROLE=role, JIANYANG_PEERS=peers), \
                    patch.object(performance_split.PeerControl, "from_environment", return_value=FakePeer()), \
                    patch.object(performance_split, "prepare_split_plan", side_effect=fake_plan), \
                    patch.object(performance_split, "port_available", lambda h, p: None), \
                    patch.object(performance_split, "start",
                                 return_value=LiveWorker() if role == "worker" else ExitedLeader()), \
                    patch.object(performance_split, "stop", lambda p: None), \
                    patch.object(performance_split, "offload", lambda l, p: None), \
                    patch.object(performance_split, "memory_figures", lambda l, p: {}):
                work, out = Path(tmp) / "work", Path(tmp) / "out"
                out.mkdir()
                if role == "leader":
                    with self.assertRaisesRegex(RuntimeError, "trace boom"):
                        performance_split.measure_split(
                            built, help_text, Path("/m.gguf"), inputs, "qwen36-35b-a3b", None,
                            server, shape, out, work=work, harness_sha="a" * 40,
                            ready_fn=Mock(side_effect=RuntimeError("trace boom")))
                    self.assertEqual(calls, [("await", "ready"), ("complete", None, "aborted")])
                else:
                    samples = performance_split.measure_split(
                        built, help_text, Path("/m.gguf"), inputs, "qwen36-35b-a3b", None,
                        server, shape, out, work=work, harness_sha="a" * 40, ready_fn=lambda p, s: None)
                    self.assertEqual(samples, [])
                    self.assertEqual(calls, [("await", None), ("worker_ready",), ("await", "complete"), ("ack",)])


class ProcessMemoryTests(unittest.TestCase):
    def test_parse_proc_status_table(self):
        cases = [
            (
                "Name:\tskippy\nVmHWM:\t   2048 kB\nVmRSS:\t   1024 kB\n"
                "RssAnon:\t    512 kB\nRssFile:\t    256 kB\nRssShmem:\t     64 kB\n",
                {
                    "peak_rss_bytes": 2048 * 1024,
                    "rss_bytes": 1024 * 1024,
                    "rss_anon_bytes": 512 * 1024,
                    "rss_file_bytes": 256 * 1024,
                    "rss_shmem_bytes": 64 * 1024,
                },
            ),
            ("VmRSS:\t  42 kB\nVmPeak:\t 99 kB\n", {"rss_bytes": 42 * 1024}),
            ("", {}),
            ("VmRSS: not_a_number kB\nVmHWM: 100 MB\n", {}),
        ]
        for text, expected in cases:
            self.assertEqual(process_memory.parse_proc_status(text), expected)

    def test_live_snapshot(self):
        snap = process_memory.snapshot(os.getpid())
        self.assertIsNotNone(snap)
        self.assertGreater(snap["rss_bytes"], 0)
        if sys.platform == "darwin":
            self.assertGreater(snap["footprint_bytes"], 0)
            self.assertGreaterEqual(snap["peak_footprint_bytes"], snap["footprint_bytes"])
        elif sys.platform.startswith("linux"):
            self.assertGreaterEqual(snap["peak_rss_bytes"], snap["rss_bytes"])

    def test_memory_monitor_tracks_peak_and_ignores_invalid_pid(self):
        for bad_pid in (None, 0, -1, True):
            with process_memory.MemoryMonitor(bad_pid, interval=0.01) as monitor:
                pass
            self.assertIsNone(monitor.summary())

        seq = iter([
            {"rss_bytes": 100, "peak_rss_bytes": 120, "footprint_bytes": 200, "peak_footprint_bytes": 250},
            {"rss_bytes": 300, "peak_rss_bytes": 320, "footprint_bytes": 500, "peak_footprint_bytes": 520},
            {"rss_bytes": 150, "peak_rss_bytes": 320, "footprint_bytes": 280, "peak_footprint_bytes": 520,
             "rss_anon_bytes": 90},
        ])
        last = {"rss_bytes": 150, "peak_rss_bytes": 320, "footprint_bytes": 280, "peak_footprint_bytes": 520,
                "rss_anon_bytes": 90}

        def fake_sampler(_pid):
            return next(seq, last)

        with process_memory.MemoryMonitor(12345, interval=0.01, sampler=fake_sampler) as monitor:
            time.sleep(0.035)
        summary = monitor.summary()
        self.assertIsNotNone(summary)
        self.assertGreaterEqual(summary["samples"], 2)
        self.assertEqual(summary["start_rss_bytes"], 100)
        self.assertEqual(summary["peak_rss_bytes"], 300)
        self.assertEqual(summary["end_rss_bytes"], 150)
        self.assertEqual(summary["process_peak_rss_bytes"], 320)
        self.assertEqual(summary["start_footprint_bytes"], 200)
        self.assertEqual(summary["peak_footprint_bytes"], 500)
        self.assertEqual(summary["end_footprint_bytes"], 280)
        self.assertEqual(summary["process_peak_footprint_bytes"], 520)
        self.assertEqual(summary["end_rss_anon_bytes"], 90)

    def test_report_rows_and_markdown_memory(self):
        mib = 1024 ** 2
        shape = {
            "context_per_lane": 8192, "warmup_requests": 0,
            "servers": [{"id": "lanes1", "lanes": 1, "pool_tokens": None, "points": [
                {"id": "single-short", "concurrency": 1, "depth": 0,
                 "input_tokens": 512, "output_tokens": 128, "requests": 8},
            ]}],
        }
        metrics = {"output_tok_s": 50.0, "ttft_ms_p50": 100.0, "itl_ms_p50": 20.0}
        with_proc = {
            "harness": "h" * 40, "scenario_sha256": "s" * 64, "started_at": "2026-12-14T00:00:00Z",
            "host": {"backend": "metal"},
            "arms": [
                {"label": "candidate", "kind": "skippy", "sha": "a" * 40, "binary_sha256": "x" * 64},
                {"label": "baseline", "kind": "skippy", "sha": "b" * 40, "binary_sha256": "y" * 64},
            ],
            "models": {"qwen35-4b": {"revision": "r1", "trained_context": 32768}},
            "samples": [
                {"model": "qwen35-4b", "round": 1, "arm": "candidate", "server": "lanes1",
                 "point": "single-short", "applied": {}, "unsupported": [], "rejected": None,
                 "metrics": metrics, "memory": {
                     "kv_caches": [{"bytes": 256 * mib, "cells": 8192}], "recurrent": [],
                     "compute_bytes": 538 * mib,
                     "process": {"peak_rss_bytes": 1000 * mib, "process_peak_rss_bytes": 1100 * mib,
                                 "peak_footprint_bytes": 3000 * mib, "process_peak_footprint_bytes": 3100 * mib,
                                 "end_rss_anon_bytes": 900 * mib, "end_rss_file_bytes": 100 * mib}}},
                {"model": "qwen35-4b", "round": 1, "arm": "baseline", "server": "lanes1",
                 "point": "single-short", "applied": {}, "unsupported": [], "rejected": None,
                 "metrics": metrics, "memory": {
                     "kv_caches": [{"bytes": 256 * mib, "cells": 8192}], "recurrent": [],
                     "compute_bytes": 1048 * mib,
                     "process": {"peak_rss_bytes": 1200 * mib, "process_peak_rss_bytes": 1250 * mib,
                                 "peak_footprint_bytes": 4000 * mib, "process_peak_footprint_bytes": 4050 * mib}}},
            ],
        }
        cand_row, base_row = list(performance_report.rows(with_proc, shape, {}, "job_1", {}))
        self.assertEqual(cand_row["memory_compute_bytes"], 538 * mib)
        self.assertEqual(cand_row["memory_kv_bytes"], 256 * mib)
        self.assertEqual(cand_row["memory_peak_rss_bytes"], 1000 * mib)
        self.assertEqual(cand_row["memory_process_peak_rss_bytes"], 1100 * mib)
        self.assertEqual(cand_row["memory_peak_footprint_bytes"], 3000 * mib)
        self.assertEqual(cand_row["memory_process_peak_footprint_bytes"], 3100 * mib)
        self.assertEqual(cand_row["memory_end_rss_anon_bytes"], 900 * mib)
        self.assertEqual(cand_row["memory_end_rss_file_bytes"], 100 * mib)
        self.assertIsNone(base_row["memory_end_rss_anon_bytes"])

        summary_rows = performance_report.summarize(with_proc["samples"])
        md = performance_report.markdown("Test", "mac", summary_rows, with_proc)
        self.assertIn("## Process memory (peak)", md)
        self.assertIn("3000.0 MiB", md)
        self.assertIn("4000.0 MiB", md)
        self.assertIn("-25.0%", md)

        without_proc = {**with_proc, "samples": [
            {**s, "memory": {}} for s in with_proc["samples"]
        ]}
        plain_row, _ = list(performance_report.rows(without_proc, shape, {}, "job_1", {}))
        self.assertIsNone(plain_row["memory_compute_bytes"])
        self.assertIsNone(plain_row["memory_kv_bytes"])
        self.assertIsNone(plain_row["memory_peak_footprint_bytes"])
        plain_md = performance_report.markdown("Test", "mac", performance_report.summarize(without_proc["samples"]),
                                               without_proc)
        self.assertNotIn("## Process memory (peak)", plain_md)

    def test_measure_records_per_point_process_memory(self):
        measure_fn = run_path(str(Path(__file__).resolve().parents[1] / "inference-performance.py"))["measure"]
        fake_proc = Mock(pid=4321)
        fake_proc.poll.return_value = None
        summaries = iter([{"peak_rss_bytes": 100, "samples": 2}, {"peak_rss_bytes": 250, "samples": 3}])

        class FakeMonitor:
            def __init__(self, pid):
                self._pid = pid

            def __enter__(self):
                return self

            def __exit__(self, *args):
                return False

            def summary(self):
                return next(summaries)

        with TemporaryDirectory() as tmp:
            work, out = Path(tmp) / "work", Path(tmp) / "out"
            out.mkdir()
            built = {"label": "candidate", "kind": "skippy", "binary": "/bin/skippy"}
            help_text = "--startup-timeout-secs --bind-addr --model-id --ctx-size --n-gpu-layers --model-path"
            server = {"id": "lanes4", "lanes": 4, "pool_tokens": None, "points": [
                {"id": "p1", "concurrency": 4, "depth": 0, "input_tokens": 64, "output_tokens": 16, "requests": 4},
                {"id": "p2", "concurrency": 4, "depth": 0, "input_tokens": 64, "output_tokens": 16, "requests": 4},
            ]}
            shape = {"context_per_lane": 512, "warmup_requests": 0, "servers": [server]}
            inputs = {"repo": "org/m", "revision": "r1", "trained_context": 4096, "tokenizer_path": "/t"}
            with patch.dict(measure_fn.__globals__, WORK=work, start=lambda *a, **kw: fake_proc,
                            stop=lambda p: None, ready=lambda p, s: None, offload=lambda l, p: None,
                            memory_figures=lambda l, p: {"compute_bytes": 999}, MemoryMonitor=FakeMonitor,
                            run_point=lambda *a, **kw: ({"output_tok_s": 10.0}, None)):
                samples = measure_fn(built, help_text, Path("/m.gguf"), inputs, "qwen35-4b", 0,
                                     server, shape, out)
        self.assertEqual([s["memory"] for s in samples], [
            {"compute_bytes": 999, "process": {"peak_rss_bytes": 100, "samples": 2}},
            {"compute_bytes": 999, "process": {"peak_rss_bytes": 250, "samples": 3}},
        ])


if __name__ == "__main__":
    unittest.main()
