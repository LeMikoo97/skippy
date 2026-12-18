"""Separate lab infrastructure failures from candidate failures without lab access."""

import io
import json
import os
import unittest
from pathlib import Path
from runpy import run_path
from tempfile import TemporaryDirectory
from unittest.mock import Mock, patch

from lib import jy_qualification
from lib.inference_outcome import FAILED, INFRASTRUCTURE, InfrastructureError, classify
from lib.jy_qualification import Pilot, PilotHTTPError

ROOT = Path(__file__).resolve().parents[2]
SHA = "a" * 40


class OutcomeTests(unittest.TestCase):
    def setUp(self):
        self.module = run_path(str(ROOT / "scripts/inference-dispatch.py"))
        self.dispatch = self.module["dispatch"]
        self.now = 0
        self.enterContext(patch("time.monotonic", side_effect=lambda: self.now))
        self.enterContext(patch("time.sleep", side_effect=self.advance))
        self.enterContext(patch("sys.stdout", io.StringIO()))
        self.enterContext(patch("sys.stderr", io.StringIO()))
        self.pilot = Mock()
        self.cleanup = Mock()
        self.row = {"id": "fixture-standalone", "model": "Fixture/Model", "mode": "standalone"}
        self.jobs = []
        self.pilot.api.side_effect = self.read
        self.enterContext(patch.dict(self.dispatch.__globals__, {
            "plan": lambda *_: {"rows": [self.row]}, "cancel": self.cleanup,
            "collect": Mock(), "NativeLogs": Mock(),
        }))

    def advance(self, seconds):
        self.now += seconds

    def read(self, method, path, body=None, *, status_deadline=None, replayable=False):
        if method == "POST":
            return {"job_id": "job_fixture"}
        job = self.jobs[0] if len(self.jobs) == 1 else self.jobs.pop(0)
        return {"id": "job_fixture", "repo_rev": SHA, **job}

    def run_dispatch(self):
        with TemporaryDirectory() as tmp:
            try:
                self.dispatch(self.pilot, "pr", SHA, Path(tmp), self.row["id"])
            finally:
                self.outcome = json.loads((Path(tmp) / "outcome.json").read_text())

    def test_success_records_a_pass(self):
        self.jobs = [{"status": "succeeded", "attempts": 1}]
        self.run_dispatch()
        self.assertEqual(self.outcome["outcome"], "passed")
        self.assertEqual(self.outcome["source_sha"], SHA)

    def test_blocked_job_stops_after_the_grace_not_the_queue_budget(self):
        self.jobs = [{"status": "blocked", "attempts": 0,
                      "status_detail": "huggingface_token_unavailable: Hugging Face OAuth is unlinked"}]
        with self.assertRaisesRegex(InfrastructureError, "Hugging Face OAuth is unlinked"):
            self.run_dispatch()
        self.assertLess(self.now, 900)
        self.assertEqual(self.outcome["outcome"], INFRASTRUCTURE)
        self.cleanup.assert_called_once()

    def test_a_block_that_clears_keeps_waiting(self):
        self.jobs = [{"status": "blocked", "attempts": 0}] * 20 + [{"status": "queued"}] + \
            [{"status": "blocked", "attempts": 0}] * 20 + [{"status": "succeeded", "attempts": 1}]
        self.run_dispatch()
        self.assertEqual(self.outcome["outcome"], "passed")

    def test_unclaimed_expiry_and_outside_cancellation_are_unjudged(self):
        for job in ({"status": "expired", "attempts": 0}, {"status": "cancelled", "attempts": 1}):
            with self.subTest(job=job):
                self.jobs = [job]
                with self.assertRaises(InfrastructureError):
                    self.run_dispatch()
                self.assertEqual(self.outcome["outcome"], INFRASTRUCTURE)

    def test_candidate_failures_and_overruns_are_failures(self):
        for job in ({"status": "failed", "attempts": 1}, {"status": "expired", "attempts": 1}):
            with self.subTest(job=job):
                self.jobs = [job]
                with self.assertRaisesRegex(RuntimeError, "failed"):
                    self.run_dispatch()
                self.assertEqual(self.outcome["outcome"], FAILED)

    def test_a_spark_that_was_not_ready_is_unjudged(self):
        self.jobs = [{"status": "failed", "attempts": 1,
                      "runs": [{"exit_code": None, "error": "job exited with code 75"}]}]
        with self.assertRaises(InfrastructureError):
            self.run_dispatch()
        self.assertEqual(self.outcome["outcome"], INFRASTRUCTURE)

    def test_a_split_whose_worker_spark_was_not_ready_is_unjudged(self):
        self.row = {"id": "fixture-split", "model": "Fixture/Model", "mode": "split"}
        members = [{"role": "leader", "job_id": "job_fixture", "status": "failed"},
                   {"role": "worker", "job_id": "job_worker", "status": "failed"}]

        def read(method, path, body=None, **_):
            if method == "POST":
                return {"job_id": "job_fixture"}
            if path.startswith("/v1/formations/"):
                return {"status": "failed", "members": members}
            if path.endswith("job_worker"):
                return {"id": "job_worker", "status": "failed", "runs": [{"exit_code": 75}]}
            return {"id": "job_fixture", "repo_rev": SHA, "status": "failed", "attempts": 1,
                    "formation_id": "frm_fixture", "runs": [{"error": "job exited with code 1"}]}

        self.pilot.api.side_effect = read
        with patch.dict(self.dispatch.__globals__, {"launch": lambda *_: {"job_id": "job_fixture"}}):
            with self.assertRaisesRegex(InfrastructureError, "worker's Spark was not ready"):
                self.run_dispatch()
        self.assertEqual(self.outcome["outcome"], INFRASTRUCTURE)

    def test_an_ordinary_native_failure_is_still_the_candidate(self):
        self.jobs = [{"status": "failed", "attempts": 1, "runs": [{"error": "job exited with code 1"}]}]
        with self.assertRaisesRegex(RuntimeError, "failed: failed"):
            self.run_dispatch()
        self.assertEqual(self.outcome["outcome"], FAILED)

    def test_status_outage_keeps_waiting_for_the_running_job(self):
        outage = PilotHTTPError("/v1/jobs/job_fixture", 500, "unexpected error")
        replies = iter([{"status": "running"}, outage, outage, TimeoutError("read"),
                        {"status": "succeeded", "attempts": 1}])

        def read(method, path, body=None, **_):
            if method == "POST":
                return {"job_id": "job_fixture"}
            reply = next(replies)
            if isinstance(reply, Exception):
                raise reply
            return {"id": "job_fixture", "repo_rev": SHA, **reply}

        self.pilot.api.side_effect = read
        self.run_dispatch()
        self.assertEqual(self.outcome["outcome"], "passed")
        self.cleanup.assert_not_called()

    def test_permanent_status_errors_still_fail_fast(self):
        self.pilot.api.side_effect = lambda method, *_, **__: (
            {"job_id": "job_fixture"} if method == "POST"
            else (_ for _ in ()).throw(PilotHTTPError("/v1/jobs/job_fixture", 403, "forbidden")))
        with self.assertRaisesRegex(PilotHTTPError, "403"):
            self.run_dispatch()
        self.assertEqual(self.now, 0)

    def test_launch_outage_retries_with_the_same_idempotency_key(self):
        outage = PilotHTTPError("/v1/repos/skippy/templates/t/launch", 500, "unexpected error")
        replies = iter([outage, outage, {"job_id": "job_fixture"}])
        bodies = []

        def post(method, path, body=None, **kwargs):
            self.assertTrue(kwargs.get("replayable"))
            bodies.append(json.dumps(body, sort_keys=True))
            reply = next(replies)
            if isinstance(reply, Exception):
                raise reply
            return reply

        self.pilot.api.side_effect = post
        launch = self.module["launch"]
        result = launch(self.pilot, "/v1/repos/skippy/templates/t/launch",
                        {"ref": SHA, "inputs": {}, "idempotency_key": "key"}, 3600, False)
        self.assertEqual(result, {"job_id": "job_fixture"})
        self.assertEqual(len(set(bodies)), 1)
        self.assertEqual(len(bodies), 3)

    def test_split_launch_outage_resends_the_same_placement(self):
        outage = PilotHTTPError("/v1/repos/skippy/templates/t/launch", 500, "unexpected error")
        replies = iter([outage, {"job_id": "job_fixture"}])
        bodies = []

        def api(method, path, body=None, **_):
            if method == "GET":
                return {"agents": []}
            bodies.append(json.dumps(body, sort_keys=True))
            reply = next(replies)
            if isinstance(reply, Exception):
                raise reply
            return reply

        self.pilot.api.side_effect = api
        pairs = iter([("spark-a", "spark-b"), ("spark-c", "spark-d")])
        with patch.dict(self.module["launch"].__globals__, {"placement": lambda *_: next(pairs)}):
            self.module["launch"](self.pilot, "/v1/repos/skippy/templates/t/launch",
                                  {"ref": SHA, "inputs": {}, "idempotency_key": "key"}, 3600, True)
        self.assertEqual(len(bodies), 2)
        self.assertEqual(bodies[0], bodies[1])
        self.assertIn("spark-a", bodies[0])

    def test_interrupted_controller_judges_nothing(self):
        self.assertEqual(classify(KeyboardInterrupt("received signal 15")), INFRASTRUCTURE)
        self.assertEqual(classify(ValueError("JY result source SHA mismatch")), FAILED)


class QueuedSplitTests(unittest.TestCase):
    def setUp(self):
        self.module = run_path(str(ROOT / "scripts/inference-dispatch.py"))
        self.dispatch = self.module["dispatch"]
        self.now = 0
        self.enterContext(patch("time.monotonic", side_effect=lambda: self.now))
        self.enterContext(patch("time.sleep", side_effect=self.advance))
        self.enterContext(patch("sys.stdout", io.StringIO()))
        self.enterContext(patch("sys.stderr", io.StringIO()))
        self.enterContext(patch.dict(os.environ, RUNNER_NAME="jy-agt_runner"))
        self.pilot = Mock(spec=Pilot)
        self.pilot.api.side_effect = self.api
        self.row = {"id": "fixture-split", "model": "Fixture/Model", "mode": "split"}
        self.verify = Mock()
        self.enterContext(patch.dict(self.dispatch.__globals__, {
            "plan": lambda *_: {"rows": [self.row]}, "collect": Mock(), "NativeLogs": Mock(),
            "verify_split_peer": self.verify,
        }))
        self.output = Path(self.enterContext(TemporaryDirectory()))
        self.requests = []
        self.inventory_reads = 0
        self.placed = 0
        self.completed = 0
        self.native_result = "succeeded"
        self.stop_waiting = "waiting"
        self.lose_launch_ack = False

    def advance(self, seconds):
        self.now += seconds

    def group(self):
        group = {"id": "frm_fixture", "wait": {"detail": "lab occupied", "holds": []}, "members": []}
        if self.now < self.placed:
            return {**group, "status": self.stop_waiting}
        status = self.native_result if self.now >= self.completed else "running"
        return {**group, "status": status, "members": [
            {"role": "leader", "job_id": "job_fixture", "node": "spark-a", "status": status},
            {"role": "worker", "job_id": "job_worker", "node": "spark-b",
             "status": "succeeded" if status == "failed" else status},
        ]}

    def api(self, method, path, body=None, *, replayable=False, **_):
        if path == "/v1/agents":
            self.inventory_reads += 1
            agent = {"host": {"gpu": "NVIDIA GB10"}, "network": "james-lab",
                     "online": True, "enabled": True, "drain": False,
                     "active_runs": [{"job_name": "another job"}]}
            return {"agents": [
                {**agent, "id": "agt_a", "node": "spark-a"},
                {**agent, "id": "agt_b", "node": "spark-b"},
                {**agent, "id": "agt_runner", "node": "spark-runner"},
                {**agent, "id": "agt_c", "node": "spark-c", "network": "other-lab"},
                {**agent, "id": "agt_d", "node": "other-gpu", "host": {"gpu": "NVIDIA RTX 5080"}},
            ]}
        if method == "POST":
            self.assertTrue(replayable)
            self.assertEqual(path, "/v1/repos/skippy/templates/inference-pr-split-queued/launch")
            self.requests.append(json.dumps(body, sort_keys=True))
            if self.lose_launch_ack and len(self.requests) == 1:
                raise TimeoutError("launch response lost")
            return {"formation_id": "frm_fixture", "job_id": "frm_fixture",
                    "formation_status": "starting" if self.lose_launch_ack else "waiting"}
        if path == "/v1/formations/frm_fixture":
            self.assertEqual(json.loads((self.output / "jobs.json").read_text()), ["frm_fixture"])
            return self.group()
        self.assertEqual(path, "/v1/jobs/job_fixture")
        self.assertGreaterEqual(self.now, self.placed, "leader must exist before it is read")
        status = self.native_result if self.now >= self.completed else "queued"
        return {"id": "job_fixture", "formation_id": "frm_fixture", "repo_rev": SHA, "status": status,
                "attempts": 1, "runs": [{"exit_code": 1}] if status == "failed" else []}

    def run_dispatch(self):
        self.dispatch(self.pilot, "pr", SHA, self.output, self.row["id"], queue_pr_split=True)

    def evidence(self, name):
        return json.loads((self.output / name).read_text())

    def test_busy_sparks_can_queue_and_a_replay_recovers_the_formation(self):
        self.lose_launch_ack = True
        self.placed, self.completed = 5370, 6000
        self.run_dispatch()
        body = json.loads(self.requests[0])
        self.assertEqual(self.requests, [self.requests[0]] * 2)
        self.assertEqual(self.inventory_reads, 1)
        self.assertEqual(body["nodes"], ["spark-a", "spark-b"])
        self.assertEqual(body["wait"], {"timeout_s": 5400, "same_network": True})
        self.assertEqual(body["ref"], SHA)
        self.assertEqual(body["inputs"], {"profile": "pr", "model": "Model", "model_key": "fixture"})
        self.assertEqual(self.evidence("fixture-split-placement.json")["nodes"], ["spark-a", "spark-b"])
        self.assertEqual(self.evidence("outcome.json")["outcome"], "passed")
        self.assertEqual(self.now, 6000)
        self.verify.assert_called_once()

    def test_unplaced_terminal_statuses_produce_infrastructure_outcomes(self):
        self.placed = float("inf")
        for status in ("expired", "cancelled", "failed"):
            with self.subTest(status=status):
                self.stop_waiting = status
                with self.assertRaisesRegex(InfrastructureError, f"without members \\({status}\\)"):
                    self.run_dispatch()
                self.assertEqual(self.evidence("outcome.json")["outcome"], INFRASTRUCTURE)
        self.verify.assert_not_called()

    def test_cleanup_cancels_the_formation_while_waiting_or_after_placement(self):
        ledger = self.output / "jobs.json"
        ledger.write_text('["frm_fixture"]')
        for group in ({"status": "waiting", "members": []},
                      {"status": "running", "members": [{"status": "running"}]}):
            with self.subTest(group=group):
                pilot = Mock(spec=Pilot)
                pilot.api.return_value = group
                self.module["cancel"](pilot, ledger)
                pilot.api.assert_called_with("POST", "/v1/formations/frm_fixture/cancel", replayable=True)

    def test_a_placed_split_native_failure_still_fails_the_candidate(self):
        self.native_result = "failed"
        with self.assertRaisesRegex(RuntimeError, "fixture-split failed: failed"):
            self.run_dispatch()
        self.assertEqual(self.evidence("outcome.json")["outcome"], FAILED)
        self.verify.assert_not_called()


class SignInTests(unittest.TestCase):
    def setUp(self):
        self.pilot = Pilot()
        self.enterContext(patch.dict("os.environ", {"JIANYANG_INFERENCE_SSH_KEY": "fixture"}))
        self.enterContext(patch.object(jy_qualification.random, "uniform", return_value=0))
        self.enterContext(patch.object(jy_qualification.sys, "stderr", io.StringIO()))
        self.now = 0
        self.enterContext(patch.object(jy_qualification.time, "monotonic", side_effect=lambda: self.now))
        self.enterContext(patch.object(jy_qualification.time, "sleep", side_effect=self.advance))

    def advance(self, seconds):
        self.now += seconds

    def test_sign_in_outage_is_retried_with_a_fresh_challenge(self):
        outage = PilotHTTPError("/v1/auth/login", 500, "/v1/auth/login authentication request failed")
        with patch.object(self.pilot, "sign_in", side_effect=[outage, outage, "token"]) as sign_in:
            self.assertEqual(self.pilot.auth(), "token")
        self.assertEqual(sign_in.call_count, 3)

    def test_sign_in_gives_up_after_its_budget(self):
        outage = PilotHTTPError("/v1/auth/challenge", 503, "unavailable")
        with patch.object(self.pilot, "sign_in", side_effect=outage) as sign_in:
            with self.assertRaises(PilotHTTPError):
                self.pilot.auth()
        self.assertLessEqual(self.now, jy_qualification.AUTH_BUDGET)
        self.assertGreater(sign_in.call_count, 3)

    def test_rejected_key_is_not_retried(self):
        rejected = PilotHTTPError("/v1/auth/login", 403, "/v1/auth/login authentication request failed")
        with patch.object(self.pilot, "sign_in", side_effect=rejected) as sign_in:
            with self.assertRaises(PilotHTTPError):
                self.pilot.auth()
        sign_in.assert_called_once()


if __name__ == "__main__":
    unittest.main()
