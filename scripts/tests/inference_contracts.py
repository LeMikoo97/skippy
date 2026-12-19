"""Offline checks for inference planning and protected placement."""

import base64
import io
import json
import os
import unittest
from pathlib import Path
from runpy import run_path
from tempfile import TemporaryDirectory
from urllib.error import HTTPError
from unittest.mock import Mock, patch

from lib import inference_checks, inference_ladder, inference_metal, inference_throughput, inference_probe
from lib.inference_inputs import fixture
from lib.inference_outcome import INFRASTRUCTURE, InfrastructureError, classify
from lib.jy_qualification import Pilot, PilotHTTPError, placement


class LadderTests(unittest.TestCase):
    sha = "0123456789abcdef0123456789abcdef01234567"

    def test_short_profile(self):
        plan = inference_ladder.plan("pr", self.sha)
        rows = plan["rows"]
        self.assertEqual(len(rows), 7)
        self.assertEqual(len({row["architecture"] for row in rows}), 4)
        self.assertEqual(sum(row["mode"] == "split" for row in rows), 3)
        self.assertNotIn("qwen35-4b-split", {row["id"] for row in rows})
        self.assertEqual(plan["performance_claim"], "smoke-only")
        for row in rows:
            self.assertEqual(row["machines"], 2 if row["mode"] == "split" else 1)
            self.assertEqual(row["checks"], ["gpu-startup", "scored-quality", "responses", "streaming-smoke",
                                             "bounded-throughput-probes"])

    def test_extended_profiles(self):
        nightly = inference_ladder.plan("nightly", self.sha)["rows"]
        release = inference_ladder.plan("release", self.sha)["rows"]
        self.assertEqual(nightly, release)
        self.assertEqual(len({row["id"] for row in release}), 12)
        self.assertEqual({row["id"] for row in release if row["mode"] == "split"}, {
            "qwen38-27b-split", "qwen3-coder-30b-a3b-split",
            "qwen36-35b-a3b-split", "qwen38-flash-next-split",
        })

    def test_invalid_source_and_duplicate_model(self):
        for sha in ("main", "pr:1", "", "a" * 39 + "z"):
            with self.assertRaises(ValueError):
                inference_ladder.plan("pr", sha)
        ladder = inference_ladder.read_json(inference_ladder.LADDER)
        ladder["models"].append(ladder["models"][0])
        with patch.object(inference_ladder, "read_json", return_value=ladder):
            with self.assertRaises(ValueError):
                inference_ladder.plan("pr", self.sha)

    def test_queued_split_uses_the_admitted_commits_template(self):
        root = Path(__file__).resolve().parents[2]
        detect = run_path(str(root / "scripts/inference-plan.py"))["detect_queued_pr_split"]
        templates = json.loads((root / ".gi/templates.yaml").read_text())
        for has_template in (False, True):
            with self.subTest(has_template=has_template):
                rows = inference_ladder.matrix("pr", self.sha)
                definition = {"templates": [t for t in templates["templates"] if
                              has_template or t["key"] != "inference-pr-split-queued"]}
                github = Mock(return_value={"encoding": "base64",
                                            "content": base64.b64encode(json.dumps(definition).encode())})
                with patch.dict(detect.__globals__, github=github):
                    detect(rows, self.sha)
                github.assert_called_once_with(
                    f"repos/Mesh-LLM/skippy/contents/.gi/templates.yaml?ref={self.sha}")
                self.assertEqual([row["mode"] for row in rows if row.get("queue_pr_split")],
                                 ["split"] * 3 if has_template else [])

    def test_queued_template_keeps_both_roles_and_the_pr_spark_pool(self):
        templates = json.loads(Path(".gi/templates.yaml").read_text())["templates"]
        templates = {template["key"]: template for template in templates}
        legacy = templates["inference-pr-split"]
        queued = templates["inference-pr-split-queued"]
        leader, worker = queued["roles"]
        self.assertEqual((leader["name"], leader["count"]), ("leader", 1))
        self.assertEqual((worker["name"], worker["count"]), ("worker", 1))
        pools = {arg["key"]: [value["value"] for value in arg["choices"]]
                 for arg in legacy["inputs"] if arg["key"].endswith("_node")}
        self.assertEqual(leader["nodes"], pools["leader_node"])
        self.assertEqual(worker["nodes"], pools["worker_node"])
        for field in ("build", "budget", "command", "rendezvous"):
            self.assertEqual(queued[field], legacy[field])


class PilotRequestTests(unittest.TestCase):
    def test_jy_requests_identify_the_client(self):
        pilot = Pilot()
        with patch.object(pilot.opener, "open") as send:
            send.return_value.__enter__.return_value.read.return_value = b'{"ok":true}'
            self.assertEqual(pilot.request("POST", "/v1/auth/challenge", {}), {"ok": True})
        request = send.call_args.args[0]
        self.assertEqual(request.get_header("User-agent"), "skippy-inference-ci/1.0")

    def test_authentication_failures_name_the_endpoint_and_redact_the_response(self):
        pilot = Pilot()
        response = HTTPError("https://pilot.jianyang.cloud/v1/auth/login", 403, "Forbidden",
                             {}, io.BytesIO(b"sensitive authentication response"))
        with patch.object(pilot.opener, "open", side_effect=response):
            with self.assertRaisesRegex(RuntimeError,
                                        r"^JY HTTP 403: /v1/auth/login authentication request failed$"):
                pilot.request("POST", "/v1/auth/login", {})


class ThroughputTests(unittest.TestCase):
    run_id = "run_test"
    prefix = f"/v1/artifacts/{run_id}/raw/"

    def test_late_artifact_produces_throughput_receipt(self):
        sha = "a" * 40
        model = "qwen35-4b"
        row = {"id": model + "-standalone", "mode": "standalone"}
        job = {"id": "job_test", "repo_rev": sha, "status": "succeeded",
               "runs": [{"id": self.run_id, "status": "succeeded"}]}
        qualification = {"source_sha": sha, "model": model, "mode": "standalone",
                         "profile": "pr", "status": "passed"}
        cases = json.loads(Path("ci/inference-quality.json").read_text())
        response = {"timings": {"prompt_n": 3, "prompt_ms": 2, "predicted_n": 1, "predicted_ms": 3},
                    "usage": {"prompt_tokens_details": {"cached_tokens": 1}}}
        samples = [{"case": case, "response": response, "passed": True} for case in cases]
        inputs = fixture(model)
        coordinate = f'{inputs["repo"]}@{inputs["revision"]}'
        probes = {"schema_version": 1, "workload": inference_probe.WORKLOAD,
                  "status": "passed", "samples": []}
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
        quality_path = self.prefix + "quality.json"
        missing = HTTPError("https://pilot.jianyang.cloud" + quality_path, 404, "Not Found", {},
                            io.BytesIO(b'{"error":"not_found","message":"artifact not found"}'))
        pilot = Pilot()
        replies = [io.BytesIO(json.dumps(qualification).encode()), missing,
                   io.BytesIO(json.dumps(samples).encode()), io.BytesIO(json.dumps(probes).encode())]
        with TemporaryDirectory() as directory, patch.object(pilot, "auth", return_value="test"), \
                patch.object(pilot.opener, "open", side_effect=replies) as send, \
                patch.object(inference_throughput.time, "sleep") as sleep:
            output = Path(directory)
            inference_throughput.collect(pilot, job, row, sha, output, model)
            receipt = json.loads((output / (row["id"] + "-throughput.json")).read_text())

        self.assertEqual(receipt["run_id"], self.run_id)
        self.assertEqual(receipt["requests"], len(cases))
        self.assertEqual(receipt["prefill_tokens"], 603)
        self.assertEqual(receipt["decode_tokens"], 384)
        self.assertEqual(receipt["workload"], inference_probe.WORKLOAD)
        self.assertEqual(receipt["decode_ms"], 3 * len(cases))
        self.assertEqual([call.args[0].selector for call in send.call_args_list],
                         [self.prefix + "qualification.json", quality_path, quality_path,
                          self.prefix + "throughput-probe.json"])
        sleep.assert_called_once_with(inference_throughput.ARTIFACT_RETRY_DELAY)

    def test_receipt_can_arrive_after_the_original_retry_window(self):
        path = self.prefix + "qualification.json"
        receipt = {"status": "passed"}
        pilot = Mock(spec=Pilot)
        pilot.api.side_effect = [PilotHTTPError(path, 404, "artifact not found")] * 12 + [receipt]
        with patch.object(inference_throughput.time, "sleep") as sleep:
            self.assertEqual(inference_throughput.fetch_artifact(pilot, self.run_id, "qualification.json"), receipt)
        self.assertEqual(sleep.call_count, 12)

    def test_persistent_404_stops_and_names_the_artifact(self):
        path = self.prefix + "qualification.json"
        pilot = Mock(spec=Pilot)
        pilot.api.side_effect = PilotHTTPError(path, 404, "artifact not found")
        with patch.object(inference_throughput.time, "sleep") as sleep:
            with self.assertRaisesRegex(InfrastructureError, r"run_test/qualification\.json: JY HTTP 404") as failure:
                inference_throughput.fetch_artifact(pilot, self.run_id, "qualification.json")
        self.assertEqual(classify(failure.exception), INFRASTRUCTURE)
        self.assertEqual(pilot.api.call_count, inference_throughput.ARTIFACT_RETRIES + 1)
        self.assertEqual(sleep.call_count, inference_throughput.ARTIFACT_RETRIES)

    def test_other_http_errors_are_not_retried(self):
        for path, status in [(self.prefix + "quality.json", 403), ("/v1/auth/login", 404)]:
            with self.subTest(path=path, status=status):
                pilot = Mock(spec=Pilot)
                pilot.api.side_effect = PilotHTTPError(path, status, "request failed")
                with patch.object(inference_throughput.time, "sleep") as sleep:
                    with self.assertRaisesRegex(RuntimeError, rf"run_test/quality\.json: JY HTTP {status}"):
                        inference_throughput.fetch_artifact(pilot, self.run_id, "quality.json")
                pilot.api.assert_called_once_with("GET", self.prefix + "quality.json")
                sleep.assert_not_called()


class PlacementTests(unittest.TestCase):
    def test_two_distinct_hosts_on_one_network(self):
        def agent(name, network, runs):
            return {"id": name, "node": name, "online": True, "enabled": True, "drain": False,
                    "network": network, "host": {"gpu": "NVIDIA GB10"}, "active_runs": runs}

        source = "a" * 40
        agents = {"agents": [
            agent("controller", "dan-lab", []),
            agent("first", "dan-lab", [{"job_name": "skippy-inference-standalone-" + source[:12]}]),
            agent("second", "dan-lab", []),
            agent("elsewhere", "james-lab", []),
        ]}
        self.assertEqual(placement(agents, "controller", 0, source), ("first", "second"))
        with self.assertRaises(ValueError):
            placement(agents, "controller", 0, "b" * 40)


class ForkAdmissionTests(unittest.TestCase):
    def test_only_protected_approved_fork_caller_can_admit_current_fork_source(self):
        admit = run_path(str(Path(__file__).resolve().parents[1] / "inference-plan.py"))["admit_pr"]
        sha = "a" * 40
        pr = {"number": 12, "state": "open", "user": {"login": "outside"},
              "head": {"sha": sha, "repo": {"full_name": "outside/skippy"}}}
        caller = "Mesh-LLM/skippy/.github/workflows/fork-native.yml@refs/heads/main"
        for event, workflow, allowed in [("workflow_run", caller, True),
                                         ("pull_request_target", caller, False),
                                         ("pull_request", caller, False),
                                         ("workflow_run", caller.replace("main", "feature"), False),
                                         ("workflow_run", caller.replace("fork-native", "other"), False)]:
            with self.subTest(event=event, workflow=workflow), \
                    patch.dict(os.environ, GITHUB_EVENT_NAME=event, GITHUB_WORKFLOW_REF=workflow, APPROVED_FORK_PR="12"), \
                    patch.dict(admit.__globals__, github=Mock(side_effect=[pr if allowed else [pr], pr])):
                if allowed:
                    admit(sha)
                else:
                    with self.assertRaisesRegex(ValueError, "protected approved-fork controller"):
                        admit(sha)
        with patch.dict(os.environ, GITHUB_EVENT_NAME="workflow_run", GITHUB_WORKFLOW_REF=caller, APPROVED_FORK_PR="12"), \
                patch.dict(admit.__globals__, github=Mock(side_effect=[pr, {"head": {"sha": "b" * 40}}])):
            with self.assertRaisesRegex(ValueError, "PR head changed"):
                admit(sha)


class PublisherAdmissionTests(unittest.TestCase):
    def setUp(self):
        self.admit = run_path(str(Path(__file__).resolve().parents[1] / "inference-plan.py"))["admit_pr"]
        self.sha = "a" * 40
        self.pr = {"number": 285, "state": "open",
                   "user": {"login": "skippy-upgrade-publisher[bot]", "type": "Bot", "id": 123},
                   "head": {"sha": self.sha, "ref": "automation/llama-aaaaaaaaaaaa",
                            "repo": {"full_name": "Mesh-LLM/skippy"}},
                   "base": {"ref": "main"}}

    def test_configured_publisher_app_and_unchanged_head_are_required(self):
        for expected, bot, accepted in [("123", 123, True), ("", 123, False), ("123", 999, False)]:
            calls = []
            pr = {**self.pr, "user": {**self.pr["user"], "id": bot}}
            def github(path):
                calls.append(path)
                if path.endswith('/pulls'):
                    return [pr]
                self.assertEqual(path, 'repos/Mesh-LLM/skippy/pulls/285')
                return pr
            with self.subTest(expected=expected, bot=bot), \
                    patch.dict(os.environ, GITHUB_EVENT_NAME="pull_request_target", SKIPPY_UPGRADE_APP_BOT_ID=expected), \
                    patch.dict(self.admit.__globals__, github=github):
                if accepted:
                    self.admit(self.sha)
                    self.assertEqual(calls[-1], 'repos/Mesh-LLM/skippy/pulls/285')
                else:
                    with self.assertRaisesRegex(ValueError, "configured upgrade publisher App"):
                        self.admit(self.sha)

    def test_app_cannot_admit_other_branches_or_a_changed_head(self):
        for field, value in [("head", "feature"), ("base", "feature")]:
            pr = {**self.pr, field: {**self.pr[field], "ref": value}}
            with self.subTest(field=field), \
                    patch.dict(os.environ, GITHUB_EVENT_NAME="pull_request_target", SKIPPY_UPGRADE_APP_BOT_ID="123"), \
                    patch.dict(self.admit.__globals__, github=Mock(return_value=[pr])):
                with self.assertRaisesRegex(ValueError, "configured upgrade publisher App"):
                    self.admit(self.sha)
        replies = [[self.pr], {**self.pr, "head": {**self.pr["head"], "sha": "b" * 40}}]
        with patch.dict(os.environ, GITHUB_EVENT_NAME="pull_request_target", SKIPPY_UPGRADE_APP_BOT_ID="123"), \
                patch.dict(self.admit.__globals__, github=Mock(side_effect=replies)):
            with self.assertRaisesRegex(ValueError, "PR head changed"):
                self.admit(self.sha)


class DependabotAdmissionTests(unittest.TestCase):
    def setUp(self):
        self.admit = run_path(str(Path(__file__).resolve().parents[1] / "inference-plan.py"))["admit_pr"]
        self.sha = "a" * 40
        self.pr = {"number": 489, "state": "open",
                   "user": {"login": "dependabot[bot]", "type": "Bot", "id": 49699333},
                   "head": {"sha": self.sha, "ref": "dependabot/cargo/sha2-0.11.3",
                            "repo": {"full_name": "Mesh-LLM/skippy"}},
                   "base": {"ref": "main"}}

    def test_dependabot_updates_are_admitted_without_a_publisher_configuration(self):
        for ref in ("dependabot/cargo/sha2-0.11.3",
                    "dependabot/github_actions/actions/checkout-7.0.1",
                    "dependabot/npm_and_yarn/docs-site/typescript-7.0.2"):
            pr = {**self.pr, "head": {**self.pr["head"], "ref": ref}}
            with self.subTest(ref=ref), \
                    patch.dict(os.environ, GITHUB_EVENT_NAME="pull_request_target"), \
                    patch.dict(self.admit.__globals__, github=Mock(side_effect=[[pr], pr])):
                self.admit(self.sha)

    def test_only_dependabot_identity_and_branch_are_admitted(self):
        cases = [
            ("user", {"login": "other-bot[bot]", "type": "Bot", "id": 49699333}),
            ("user", {"login": "dependabot[bot]", "type": "Bot", "id": 999}),
            ("head", {**self.pr["head"], "ref": "feature"}),
            ("head", {**self.pr["head"], "ref": "dependabot/../main"}),
            ("base", {**self.pr["base"], "ref": "feature"}),
        ]
        for field, value in cases:
            pr = {**self.pr, field: value}
            with self.subTest(field=field, value=value), \
                    patch.dict(os.environ, GITHUB_EVENT_NAME="pull_request_target"), \
                    patch.dict(self.admit.__globals__, github=Mock(return_value=[pr])):
                with self.assertRaisesRegex(ValueError, "configured upgrade publisher App or Dependabot"):
                    self.admit(self.sha)
        human = {**self.pr, "user": {"login": "dependabot", "type": "User", "id": 49699333}}
        with patch.dict(os.environ, GITHUB_EVENT_NAME="pull_request_target"), \
                patch.dict(self.admit.__globals__,
                           github=Mock(side_effect=[[human], {"permission": "none"}])):
            with self.assertRaisesRegex(ValueError, "not a trusted collaborator"):
                self.admit(self.sha)


class ReleaseAdmissionTests(unittest.TestCase):
    def setUp(self):
        self.admission = run_path(str(Path(__file__).resolve().parents[1] / "inference-plan.py"))
        self.admit = self.admission["admit_release_candidate"]
        self.candidate, self.base = "a" * 40, "b" * 40
        self.env = {
            "GITHUB_EVENT_NAME": "workflow_dispatch",
            "GITHUB_REF": "refs/heads/main",
            "GITHUB_WORKFLOW_REF": "Mesh-LLM/skippy/.github/workflows/release.yml@refs/heads/main",
            "GITHUB_RUN_ID": "123",
            "GITHUB_SHA": self.base,
        }
        self.ref = {"object": {"sha": self.candidate}}
        self.commit = {"parents": [{"sha": self.base}], "message": "Release\n\nSkippy-Release-Run: 123"}

    def test_staged_commit_from_manual_or_scheduled_release_is_admitted(self):
        for event in ("workflow_dispatch", "schedule"):
            github = Mock(side_effect=[self.ref, self.commit])
            with self.subTest(event=event), patch.dict(os.environ, {**self.env, "GITHUB_EVENT_NAME": event}), \
                    patch.dict(self.admit.__globals__, github=github):
                self.admit(self.candidate)
            self.assertEqual([call.args[0] for call in github.call_args_list], [
                "repos/Mesh-LLM/skippy/git/ref/heads/release-candidates/123",
                f"repos/Mesh-LLM/skippy/git/commits/{self.candidate}",
            ])

    def test_other_events_refs_and_workflows_are_rejected_before_api_access(self):
        contexts = [
            {"GITHUB_EVENT_NAME": event}
            for event in ("push", "pull_request", "pull_request_target", "workflow_run", "workflow_call")
        ] + [
            {"GITHUB_REF": "refs/heads/branch"},
            {"GITHUB_WORKFLOW_REF": "Mesh-LLM/skippy/.github/workflows/inference.yml@refs/heads/main"},
            {"GITHUB_WORKFLOW_REF": "Mesh-LLM/skippy/.github/workflows/release.yml@refs/heads/branch"},
        ]
        for context in contexts:
            github = Mock()
            with self.subTest(context=context), patch.dict(os.environ, {**self.env, **context}), \
                    patch.dict(self.admit.__globals__, github=github):
                with self.assertRaisesRegex(ValueError, "protected Release dispatch or schedule"):
                    self.admit(self.candidate)
                github.assert_not_called()

    def test_scheduled_release_requires_exact_candidate_parent_and_run_identity(self):
        mismatches = [
            ({"object": {"sha": "c" * 40}}, self.commit),
            (self.ref, {**self.commit, "parents": [{"sha": "c" * 40}]}),
            (self.ref, {**self.commit, "parents": [{"sha": self.base}, {"sha": "c" * 40}]}),
            (self.ref, {**self.commit, "message": "Release\n\nSkippy-Release-Run: 124"}),
        ]
        for ref, commit in mismatches:
            with self.subTest(ref=ref, commit=commit), \
                    patch.dict(os.environ, {**self.env, "GITHUB_EVENT_NAME": "schedule"}), \
                    patch.dict(self.admit.__globals__, github=Mock(side_effect=[ref, commit])):
                with self.assertRaisesRegex(ValueError, "does not belong"):
                    self.admit(self.candidate)

    def test_scheduled_candidate_uses_release_profile_and_candidate_source(self):
        admit = self.admission["admit"]
        planner, output = Mock(), Mock()
        with patch.dict(os.environ, {**self.env, "GITHUB_EVENT_NAME": "schedule",
                                   "GITHUB_EVENT_PATH": "event.json", "RELEASE_CANDIDATE": self.candidate}), \
                patch.dict(admit.__globals__, read_json=Mock(return_value={}), plan=planner,
                           github=Mock(side_effect=[self.ref, self.commit]), output=output):
            admit()
        planner.assert_called_once_with("release", self.candidate)
        output.assert_called_once_with(source=self.candidate, profile="release")


class MetalAdmissionTests(unittest.TestCase):
    def test_available_memory_is_bounded_by_vm_stats_and_metal_budget(self):
        stats = "Mach Virtual Memory Statistics: (page size of 16384 bytes)\nPages free: 3.\nPages inactive: 5.\n"
        self.assertEqual(inference_metal.available_memory(stats, 2**20), 8 * 16384)
        self.assertEqual(inference_metal.available_memory(stats, 65536), 65536)
        with self.assertRaisesRegex(ValueError, "could not be measured"):
            inference_metal.available_memory("invalid", 65536)

    def test_rejects_the_wrong_apple_chip(self):
        with patch.object(inference_metal.platform, "system", return_value="Darwin"), \
             patch.object(inference_metal.platform, "machine", return_value="arm64"), \
             patch.object(inference_metal, "capture", return_value="Apple M5 Max\n"):
            with self.assertRaisesRegex(ValueError, "Apple M3 Ultra"):
                inference_metal.device_and_budget()

    def test_comparisons_take_any_apple_m_series_chip_with_its_own_metal_gpu(self):
        with patch.object(inference_metal.platform, "system", return_value="Darwin"), \
             patch.object(inference_metal.platform, "machine", return_value="arm64"):
            with patch.object(inference_metal, "capture", return_value="Apple M1 Ultra\n"):
                self.assertEqual(inference_metal.chip(), "Apple M1 Ultra")
            with patch.object(inference_metal, "capture", return_value="Apple Paravirtual device\n1024\n"):
                with self.assertRaisesRegex(ValueError, "Metal device"):
                    inference_metal.working_set("Apple M1 Ultra")


class AgentXProfileTests(unittest.TestCase):
    def test_performance_sets_grace_period_and_short_socket_directory(self):
        cases = [("pr", "120", 1), ("nightly", "900", 2), ("release", "1800", 2)]
        model_fixture = {
            "tokenizer_repo": "org/model",
            "tokenizer_revision": "a" * 40,
            "tokenizer_files": ["tokenizer.json"],
        }
        corpus = {"alias": "traces", "repo": "org/corpus", "revision": "b" * 40}
        trial = {
            "request_count": {"avg": 18},
            "request_error_rate": {"avg": 0},
            "error_summary": [],
            "is_complete": True,
            "metadata": {"submission_valid": True},
        }
        real_read_json = inference_checks.read_json
        for profile, expected_duration, expected_runs in cases:
            with self.subTest(profile=profile), TemporaryDirectory() as tmp:
                root = Path(tmp)
                tokenizer_dir = root / "tokenizer"
                tokenizer_dir.mkdir()
                (tokenizer_dir / "tokenizer.json").write_text("{}", encoding="utf-8")
                output_dir = root / "out"
                output_dir.mkdir()
                recorded_cmds = []
                socket_dirs = []

                def fake_command(args, *, timeout=None, capture_stdout=False, overrides=None):
                    recorded_cmds.append(list(args))
                    if args[0] == "hf":
                        return str(tokenizer_dir)
                    socket_dir = Path(overrides["TMPDIR"])
                    self.assertEqual(socket_dir.parent, Path("/tmp"))
                    self.assertTrue(socket_dir.is_dir())
                    socket_dirs.append(socket_dir)
                    artifact_dir = Path(args[args.index("--artifact-dir") + 1])
                    for index in range(expected_runs):
                        run_dir = artifact_dir / "profile_runs" / f"run_{index + 1:04d}"
                        run_dir.mkdir(parents=True, exist_ok=True)
                        (run_dir / "profile_export_aiperf.json").write_text(json.dumps(trial), encoding="utf-8")
                    return ""

                def fake_read_json(path):
                    if Path(path) == Path("ci/inference-corpus.json"):
                        return corpus
                    return real_read_json(path)

                with patch.dict(os.environ, {"TMPDIR": str(root / ("long-job-home-" * 12))}), \
                        patch.object(inference_checks, "verify_corpus"), \
                        patch.object(inference_checks, "read_json", side_effect=fake_read_json), \
                        patch.object(inference_checks, "command", side_effect=fake_command):
                    inference_checks.performance(profile, "org/model@rev", 65536, output_dir, model_fixture)

                self.assertEqual(len(socket_dirs), 1)
                self.assertFalse(socket_dirs[0].exists())
                aiperf_cmd = next(cmd for cmd in recorded_cmds if cmd[0] == "uv")
                self.assertEqual(aiperf_cmd[aiperf_cmd.index("--benchmark-duration") + 1], expected_duration)
                self.assertEqual(aiperf_cmd[aiperf_cmd.index("--benchmark-grace-period") + 1], "300")
                if profile == "pr":
                    self.assertIn("--unsafe-override", aiperf_cmd)
                else:
                    self.assertNotIn("--unsafe-override", aiperf_cmd)


if __name__ == "__main__":
    unittest.main()
