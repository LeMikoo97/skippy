"""Failure-path contracts for controlled comparison submission and evidence."""

import http.client
import ssl
import subprocess
import tarfile
import unittest
from pathlib import Path
from runpy import run_path
from tempfile import TemporaryDirectory
from urllib.error import URLError
from unittest.mock import Mock, patch

from lib.ci_artifacts import read_json, write_json
from lib.jy_qualification import PilotHTTPError

SCRIPT = Path(__file__).resolve().parents[1] / "inference-performance.py"


class ControllerTests(unittest.TestCase):
    def setUp(self):
        self.functions = run_path(str(SCRIPT))
        self.directory = self.enterContext(TemporaryDirectory())
        self.root = Path(self.directory)

    def test_cancel_continues_after_subprocess_auth_failure(self):
        ledger = self.root / "jobs.json"
        write_json(ledger, ["job_a", "job_b"])
        pilot = Mock()
        pilot.api.side_effect = [subprocess.CalledProcessError(1, "ssh-keygen"), {"status": "queued"}, {}]
        with self.assertRaisesRegex(RuntimeError, "job_a"):
            self.functions["cancel"](pilot, ledger)
        self.assertEqual(pilot.api.call_args.args, ("POST", "/v1/jobs/job_b/cancel"))

    def test_pending_submission_replays_same_key_after_accepted_response_is_lost(self):
        dispatch = self.functions["dispatch"]
        write_json(self.root / "plan.json", {"jobs": [{"spec": {"name": "test"}, "label": "host"}]})
        for failure in (KeyboardInterrupt("cancelled"), RuntimeError("lost response")):
            with self.subTest(failure=type(failure).__name__):
                pilot = Mock()
                pilot.api.side_effect = [failure, {"id": "job_a"}, {"status": "queued"}, {}]
                with patch.dict(dispatch.__globals__, Pilot=lambda: pilot):
                    with self.assertRaises(type(failure)):
                        dispatch(self.root)
                calls = pilot.api.call_args_list
                self.assertEqual(calls[0], calls[1])
                self.assertEqual(calls[0].kwargs, {"replayable": True})
                self.assertEqual(calls[-1].args, ("POST", "/v1/jobs/job_a/cancel"))
                self.assertEqual(read_json(self.root / "jobs.json")[0]["id"], "job_a")

    def test_cancel_reads_terminal_state_after_a_lost_acknowledgement(self):
        ledger = self.root / "jobs.json"
        write_json(ledger, ["job_a"])
        pilot = Mock()
        final = {"status": "cancelled"}
        pilot.api.side_effect = [{"status": "running"}, PilotHTTPError(
            "/v1/jobs/job_a/cancel", 409, '{"error":"already_terminal"}'), final]
        observed = {}
        self.functions["cancel"](pilot, ledger, observed=observed)
        self.assertEqual(observed, {"job_a": final})
        self.assertEqual(pilot.api.call_args_list[1].kwargs, {"replayable": True})

    def test_subprocess_cleanup_failure_preserves_original_dispatch_error(self):
        dispatch = self.functions["dispatch"]
        write_json(self.root / "plan.json", {"jobs": [{"spec": {}, "label": "host"}]})
        pilot = Mock(); pilot.api.side_effect = RuntimeError("original")
        with patch.dict(dispatch.__globals__, Pilot=lambda: pilot,
                        cancel=Mock(side_effect=subprocess.TimeoutExpired("ssh-keygen", 5))):
            with self.assertRaisesRegex(RuntimeError, "original"):
                dispatch(self.root)

    def test_failed_ledger_replace_retains_pending_submission_for_recovery(self):
        save = self.functions["save_ledger"]
        ledger = self.root / "jobs.json"
        save(ledger, [{"id": None, "idempotency_key": "same-key", "spec": {}}])
        with patch.object(Path, "replace", side_effect=OSError("disk failure")):
            with self.assertRaises(OSError):
                save(ledger, [{"id": "job_a"}])
        self.assertIsNone(read_json(ledger)[0]["id"])

    def test_collection_failure_keeps_later_reports_and_writes_summary(self):
        dispatch = self.functions["dispatch"]
        write_json(self.root / "plan.json", {"pull_requests": {}, "jobs": [
            {"spec": {}, "label": "first"}, {"spec": {}, "label": "second"}]})
        pilot = Mock(); pilot.api.side_effect = [{"id": "job_a"}, {"id": "job_b"}]
        collect = Mock(side_effect=[OSError("missing artifact"), "second report retained"])
        with patch.dict(dispatch.__globals__, Pilot=lambda: pilot,
                        wait=Mock(return_value={"status": "succeeded"}), collect=collect):
            with self.assertRaisesRegex(RuntimeError, "first: collection failed"):
                dispatch(self.root)
        self.assertEqual(collect.call_count, 2)
        summary = (self.root / "summary.md").read_text()
        self.assertIn("second report retained", summary)
        self.assertIn("first: collection failed: missing artifact", summary)

    def test_recovered_id_survives_failed_status_and_retry_does_not_create_again(self):
        ledger = self.root / "jobs.json"
        write_json(ledger, [{"id": None, "spec": {}, "idempotency_key": "same"}])
        pilot = Mock()
        pilot.api.side_effect = [{"id": "job_a"}, OSError("unavailable")]
        with self.assertRaisesRegex(RuntimeError, "job_a"):
            self.functions["cancel"](pilot, ledger)
        self.assertEqual(read_json(ledger)[0]["id"], "job_a")
        pilot.reset_mock(); pilot.api.side_effect = [{"status": "queued"}, {}]
        self.functions["cancel"](pilot, ledger)
        self.assertEqual(pilot.api.call_args_list[0].args, ("GET", "/v1/jobs/job_a"))

    def test_partial_archive_is_removed_before_route_fallback(self):
        from io import BytesIO
        download = self.functions["download"]
        pilot = Mock(); pilot.auth.return_value = "fake"
        response = Mock()
        response.__enter__ = Mock(return_value=response)
        response.__exit__ = Mock(return_value=False)
        response.read.side_effect = [b"partial", OSError("truncated")]
        pilot.opener.open.side_effect = [response, OSError("missing"), OSError("missing")]
        target = self.root / "trace.tar.gz"
        with self.assertRaises(OSError):
            download(pilot, "run_a", "trace.tar.gz", target)
        self.assertEqual(list(self.root.iterdir()), [])
        pilot.opener.open.side_effect = None
        pilot.opener.open.return_value = BytesIO(b"complete")
        download(pilot, "run_a", "trace.tar.gz", target)
        self.assertEqual(target.read_bytes(), b"complete")
        self.assertEqual(list(self.root.iterdir()), [target])

    def test_polling_failure_retains_finished_job_evidence_and_original_error(self):
        dispatch = self.functions["dispatch"]
        write_json(self.root / "plan.json", {"pull_requests": {}, "jobs": [
            {"spec": {}, "label": "first"}, {"spec": {}, "label": "second"}]})
        pilot = Mock(); pilot.api.side_effect = [{"id": "job_a"}, {"id": "job_b"}]
        collect = Mock(return_value="first evidence retained")
        cancel = Mock()
        with patch.dict(dispatch.__globals__, Pilot=lambda: pilot, cancel=cancel, collect=collect,
                        wait=Mock(side_effect=[{"id": "job_a", "status": "succeeded"}, OSError("poll lost")])):
            with self.assertRaisesRegex(OSError, "poll lost"):
                dispatch(self.root)
        cancel.assert_called_once()
        collect.assert_called_once()
        self.assertIn("first evidence retained", (self.root / "summary.md").read_text())
        self.assertIn("poll lost", (self.root / "summary.md").read_text())

    def test_failed_job_keeps_its_logs_without_comparison(self):
        dispatch = self.functions["dispatch"]
        write_json(self.root / "plan.json", {"pull_requests": {}, "arms": [{"label": "candidate"}],
                                             "jobs": [{"spec": {}, "label": "host"}]})
        listing = {"artifacts": [{"key": "p/j/run_a/log/build-candidate.log"}]}
        pilot = Mock()
        pilot.api.side_effect = lambda method, route, *_, **options: (
            listing if route == "/v1/artifacts/run_a" else {"id": "job_a"}
        )
        collect, download = Mock(), Mock()
        with patch.dict(dispatch.__globals__, Pilot=lambda: pilot, collect=collect, download=download,
                        wait=Mock(return_value={"status": "failed", "runs": [{"id": "run_a"}]})):
            with self.assertRaisesRegex(RuntimeError, "host: failed"):
                dispatch(self.root)
        collect.assert_not_called()
        download.assert_called_once_with(pilot, "run_a", "build-candidate.log",
                                          self.root / "host-logs" / "build-candidate.log")

    def test_successful_collection_downloads_raw_aiperf_evidence(self):
        collect = self.functions["collect"]
        arms = [{"label": "baseline", "sha": "b"}]
        result = {"harness": "h", "arms": arms, "samples": [], "host": {"chip": "Mac"}}
        listing = {"artifacts": [{"key": "p/j/run_a/raw/aiperf.tar.gz"}, {"key": "p/j/run_a/raw/performance.json"}]}
        pilot = Mock()
        pilot.api.side_effect = lambda method, route, *_: listing if route == "/v1/artifacts/run_a" else result
        download = Mock()
        plan = {"harness": "h", "arms": arms, "trace": False, "committed_at": {}, "pull_requests": {}}
        with patch.dict(collect.__globals__, download=download, rows=lambda *_: [],
                        markdown=Mock(return_value="report")):
            collect(pilot, {"id": "job_a", "runs": [{"id": "run_a"}]}, plan, "host", self.root)
        download.assert_called_once_with(pilot, "run_a", "aiperf.tar.gz", self.root / "host-aiperf.tar.gz")

    def test_a_failed_trace_pass_is_reported_while_a_failed_round_fails_the_job(self):
        step = self.functions["measure_step"]
        work = self.root / "work"
        (work / "built").mkdir(parents=True)
        (work / "models").mkdir()
        write_json(work / "built" / "candidate.json", {"label": "candidate"})
        write_json(work / "helps.json", {"candidate": "help"})
        write_json(work / "models" / "m.json", {"model": "m.gguf", "inputs": {}})
        write_json(self.root / "performance.json", {"samples": [], "diagnostic": {"samples": [], "failures": []}})
        plan = {"arms": [{"label": "candidate"}], "rounds": 1, "trace": True, "backend": "metal"}
        overrides = dict(native_plan=lambda: plan, scenario=lambda _: {"servers": [{"id": "s"}]},
                         measure=Mock(side_effect=RuntimeError("trace failed")), BUILT=work / "built",
                         HELPS=work / "helps.json", MODELS=work / "models", TRACES=work / "traces")
        with patch.dict(step.__globals__, **overrides), \
                patch.dict("os.environ", JIANYANG_ARTIFACT_DIR=str(self.root)):
            step("m", "candidate", "s")
            with self.assertRaisesRegex(RuntimeError, "trace failed"):
                step("m", "candidate", "s", 1)
        record = read_json(self.root / "performance.json")
        self.assertEqual((record["diagnostic"]["failures"], record["samples"]), (["m/s: trace failed"], []))

    def test_cancel_continues_after_incomplete_http_response(self):
        ledger = self.root / "jobs.json"
        write_json(ledger, ["job_a", "job_b"])
        pilot = Mock()
        pilot.api.side_effect = [
            {"status": "running"},
            http.client.IncompleteRead(b"partial"),
            {"status": "queued"},
            {},
        ]
        with self.assertRaisesRegex(RuntimeError, "job_a"):
            self.functions["cancel"](pilot, ledger)
        self.assertEqual(pilot.api.call_args.args, ("POST", "/v1/jobs/job_b/cancel"))

    def test_download_rejects_short_content_length_and_falls_back_on_incomplete_read(self):
        download = self.functions["download"]
        pilot = Mock(); pilot.auth.return_value = "fake"

        def make_response(chunks, content_length=None, exc=None):
            resp = Mock()
            resp.headers = {} if content_length is None else {"Content-Length": str(content_length)}
            resp.__enter__ = Mock(return_value=resp)
            resp.__exit__ = Mock(return_value=False)
            if exc is not None:
                resp.read.side_effect = [*chunks, exc]
            else:
                resp.read.side_effect = [*chunks, b""]
            return resp

        target = self.root / "traces.tar.gz"
        short_resp = make_response([b"half"], content_length=10)
        incomplete_resp = make_response([b"part"], exc=http.client.IncompleteRead(b"part"))
        good_resp = make_response([b"complete"], content_length=8)
        pilot.opener.open.side_effect = [short_resp, incomplete_resp, good_resp]
        download(pilot, "run_a", "traces.tar.gz", target)
        self.assertEqual(target.read_bytes(), b"complete")
        self.assertEqual(list(self.root.iterdir()), [target])

        # All routes failing with IncompleteRead still keeps comparison in collect().
        collect = self.functions["collect"]
        arms = [{"label": "baseline", "sha": "b"}]
        result = {"harness": "h", "arms": arms, "samples": [], "host": {"chip": "Mac"}}
        pilot2 = Mock()
        pilot2.api.side_effect = lambda method, route, *_: {"artifacts": []} if route == "/v1/artifacts/run_a" else result
        plan = {"harness": "h", "arms": arms, "trace": True, "committed_at": {}, "pull_requests": {}}
        dl = Mock(side_effect=[None, http.client.IncompleteRead(b"part")])
        with patch.dict(collect.__globals__, download=dl, rows=lambda *_: [], markdown=Mock(return_value="report")):
            rendered = collect(pilot2, {"id": "job_a", "runs": [{"id": "run_a"}]}, plan, "host", self.root)
        self.assertIn("report", rendered)
        self.assertIn("Diagnostic trace archive unavailable", rendered)

    def test_polling_failure_still_collects_later_job_that_succeeded_during_cleanup(self):
        dispatch = self.functions["dispatch"]
        write_json(self.root / "plan.json", {"pull_requests": {}, "jobs": [
            {"spec": {}, "label": "node_a"}, {"spec": {}, "label": "node_b"}]})
        pilot = Mock()
        pilot.api.side_effect = [
            {"id": "job_a"},
            {"id": "job_b"},
            {"id": "job_a", "status": "running"},
            {},
            {"id": "job_b", "status": "succeeded", "runs": [{"id": "run_b"}]},
        ]
        collect = Mock(return_value="node_b report retained")
        with patch.dict(dispatch.__globals__, Pilot=lambda: pilot, collect=collect,
                        wait=Mock(side_effect=OSError("poll lost on node_a"))):
            with self.assertRaisesRegex(OSError, "poll lost on node_a"):
                dispatch(self.root)
        collect.assert_called_once()
        self.assertEqual(collect.call_args.args[1]["id"], "job_b")
        self.assertEqual(collect.call_args.args[3], "node_b")
        summary = (self.root / "summary.md").read_text()
        self.assertIn("node_b report retained", summary)
        self.assertIn("poll lost on node_a", summary)

    def test_trace_archive_failure_removes_partial_file_and_keeps_measurements(self):
        finish = self.functions["finish_measurement"]
        work = self.root / "work"
        traces = work / "traces"
        traces.mkdir(parents=True)
        (traces / "m1-s.otlp.jsonl").write_text("{}", encoding="utf-8")
        write_json(self.root / "performance.json", {
            "samples": [{"model": "m1", "round": 1}, {"model": "m1", "round": 1}],
            "diagnostic": {"samples": [], "failures": []},
        })
        real_tar_open = tarfile.open

        def failing_tar_open(name, *args, **kwargs):
            if Path(name).name == "traces.tar.gz":
                Path(name).write_bytes(b"partial")
                raise OSError("disk full writing trace archive")
            return real_tar_open(name, *args, **kwargs)

        with patch.dict(finish.__globals__, WORK=work, TRACES=traces), \
                patch.dict("os.environ", JIANYANG_ARTIFACT_DIR=str(self.root)), \
                patch.object(tarfile, "open", side_effect=failing_tar_open):
            finish()
        self.assertFalse((self.root / "traces.tar.gz").exists())
        result = read_json(self.root / "performance.json")
        self.assertEqual(len(result["samples"]), 2)
        self.assertTrue(any("traces.tar.gz" in f for f in result["diagnostic"]["failures"]))

    def test_trace_archive_failure_preserves_intact_performance_json_when_rewrite_hits_enospc(self):
        finish = self.functions["finish_measurement"]
        work = self.root / "work"
        traces = work / "traces"
        traces.mkdir(parents=True)
        (traces / "m1-s.otlp.jsonl").write_text("{}", encoding="utf-8")
        write_json(self.root / "performance.json", {
            "samples": [{"model": "m1", "round": 1}, {"model": "m1", "round": 1}],
            "diagnostic": {"samples": [], "failures": []},
        })
        real_tar_open = tarfile.open
        real_write_json = finish.__globals__["write_json"]

        def failing_tar_open(name, *args, **kwargs):
            if Path(name).name == "traces.tar.gz":
                Path(name).write_bytes(b"partial")
                raise OSError("No space left on device")
            return real_tar_open(name, *args, **kwargs)

        def failing_pending_write(path, data):
            if Path(path).name == "performance.json.pending":
                raise OSError("No space left on device")
            return real_write_json(path, data)

        with patch.dict(finish.__globals__, write_json=failing_pending_write, WORK=work, TRACES=traces), \
                patch.dict("os.environ", JIANYANG_ARTIFACT_DIR=str(self.root)), \
                patch.object(tarfile, "open", side_effect=failing_tar_open):
            finish()
        self.assertFalse((self.root / "traces.tar.gz").exists())
        self.assertFalse((self.root / "performance.json.pending").exists())
        result = read_json(self.root / "performance.json")
        self.assertEqual(len(result["samples"]), 2)

    def test_cleanup_ledger_read_failure_does_not_mask_original_polling_error(self):
        dispatch = self.functions["dispatch"]
        write_json(self.root / "plan.json", {"pull_requests": {}, "jobs": [
            {"spec": {}, "label": "node_a"}]})
        pilot = Mock(); pilot.api.return_value = {"id": "job_a"}

        def corrupt_ledger(_pilot, ledger, observed=None, **_kw):
            ledger.write_text("{not valid json", encoding="utf-8")
            raise OSError("cancel failed")

        with patch.dict(dispatch.__globals__, Pilot=lambda: pilot, cancel=corrupt_ledger,
                        wait=Mock(side_effect=RuntimeError("original poll error"))):
            with self.assertRaisesRegex(RuntimeError, "original poll error"):
                dispatch(self.root)
        self.assertIn("original poll error", (self.root / "summary.md").read_text())

    def test_dispatch_wait_and_cancel_route_split_formations_and_collect_worker_logs(self):
        dispatch = self.functions["dispatch"]
        cancel = self.functions["cancel"]
        write_json(self.root / "plan.json", {
            "pull_requests": {},
            "jobs": [{"kind": "formation", "label": "spark-1-spark-2",
                      "leader": "spark-1", "worker": "spark-2", "spec": {"executor": "lab"}}],
        })
        api_calls = []

        class FakePilot:
            def api(self, method, path, body=None, **options):
                api_calls.append((method, path))
                if method == "POST" and path == "/v1/formations":
                    assert options["replayable"]
                    return {"id": "frm_123", "status": "starting"}
                if method == "GET" and path == "/v1/formations/frm_123":
                    return {
                        "id": "frm_123", "status": "succeeded",
                        "members": [
                            {"role": "leader", "job_id": "job_lead", "status": "succeeded"},
                            {"role": "worker", "job_id": "job_work", "status": "succeeded"},
                        ],
                    }
                if method == "GET" and path == "/v1/jobs/job_lead":
                    return {"id": "job_lead", "status": "succeeded", "runs": [{"id": "run_lead"}]}
                if method == "GET" and path == "/v1/jobs/job_work":
                    return {"id": "job_work", "status": "succeeded", "runs": [{"id": "run_work"}]}
                if method == "POST" and path == "/v1/formations/frm_123/cancel":
                    return {"status": "cancelled"}
                raise AssertionError(f"unexpected {method} {path}")

        collected, kept = [], []
        with patch.dict(dispatch.__globals__, Pilot=FakePilot,
                        collect=lambda p, j, pl, lbl, ev: (collected.append((j["id"], lbl)), "report")[1],
                        keep_logs=lambda p, rid, lbl, ev, exports=True: kept.append((rid, lbl, exports))):
            dispatch(self.root)
        self.assertIn(("POST", "/v1/formations"), api_calls)
        self.assertEqual(collected, [("job_lead", "spark-1-spark-2")])
        self.assertEqual(kept, [("run_work", "spark-1-spark-2-worker", False)])
        self.assertTrue((self.root / "frm_123-formation.json").is_file())

        # Cancellation of a running formation uses /v1/formations/<id>/cancel
        running_calls = []
        ledger = self.root / "cancel-ledger.json"
        write_json(ledger, [{"id": "frm_999", "kind": "formation", "spec": {}, "idempotency_key": "k1"}])

        class RunningPilot:
            def api(self, method, path, body=None, **options):
                running_calls.append((method, path))
                if method == "GET":
                    return {"id": "frm_999", "status": "running"}
                return {"status": "cancelled"}

        cancel(RunningPilot(), ledger)
        self.assertEqual(running_calls, [("GET", "/v1/formations/frm_999"), ("POST", "/v1/formations/frm_999/cancel")])

    def test_wait_recovers_from_tls_eof_on_job_and_formation_status(self):
        wait = self.functions["wait"]
        for path, identifier, kind, terminal in (
            ("/v1/jobs/job_a", "job_a", "job", {"status": "succeeded"}),
            ("/v1/formations/frm_a", "frm_a", "formation", {"status": "succeeded", "members": []}),
        ):
            with self.subTest(kind=kind):
                pilot = Mock()
                pilot.api.side_effect = [URLError(ssl.SSLEOFError()), terminal]
                clock = Mock(monotonic=Mock(return_value=10))
                with patch.dict(wait.__globals__, time=clock):
                    wait(pilot, identifier, self.root, 100, kind=kind)
                clock.sleep.assert_called_once_with(30)
                self.assertEqual(pilot.api.call_count, 2)
                for request in pilot.api.call_args_list:
                    self.assertEqual(request.args, ("GET", path))
                    self.assertEqual(request.kwargs, {"status_deadline": 100})

    def test_cancel_recovery_resolves_terminal_formation_members_and_preserves_poll_error(self):
        dispatch = self.functions["dispatch"]
        write_json(self.root / "plan.json", {
            "pull_requests": {},
            "jobs": [
                {"kind": "formation", "label": "frm-1", "leader": "s1", "worker": "s2", "spec": {"executor": "lab"}},
                {"kind": "formation", "label": "frm-2", "leader": "s3", "worker": "s4", "spec": {"executor": "lab"}},
            ],
        })

        class RecoveryPilot:
            def api(self, method, path, body=None, **options):
                if method == "POST" and path == "/v1/formations":
                    assert options["replayable"]
                    return {"id": f"frm_{len(api_ids) + 1}", "status": "starting"}
                if method == "GET" and path == "/v1/formations/frm_1":
                    return {"id": "frm_1", "status": "running"}
                if method == "POST" and path == "/v1/formations/frm_1/cancel":
                    return {"status": "cancelled"}
                if method == "GET" and path == "/v1/formations/frm_2":
                    return {"id": "frm_2", "status": "failed", "members": [
                        {"role": "leader", "job_id": "job_l2", "status": "failed"},
                        {"role": "worker", "job_id": "job_w2", "status": "cancelled"},
                    ]}
                if method == "GET" and path == "/v1/jobs/job_l2":
                    return {"id": "job_l2", "status": "failed", "runs": [{"id": "run_l2"}]}
                if method == "GET" and path == "/v1/jobs/job_w2":
                    return {"id": "job_w2", "status": "cancelled", "runs": [{"id": "run_w2"}]}
                raise AssertionError(f"unexpected {method} {path}")

        api_ids = []
        pilot = RecoveryPilot()
        orig_api = pilot.api

        def tracked_api(method, path, body=None, **options):
            res = orig_api(method, path, body, **options)
            if method == "POST" and path == "/v1/formations":
                api_ids.append(res["id"])
            return res

        pilot.api = tracked_api
        kept = []
        with patch.dict(dispatch.__globals__, Pilot=lambda: pilot,
                        wait=Mock(side_effect=OSError("poll lost on frm_1")),
                        keep_logs=lambda p, rid, lbl, ev, exports=True: kept.append((rid, lbl, exports))):
            with self.assertRaisesRegex(OSError, "poll lost on frm_1"):
                dispatch(self.root)
        self.assertEqual(kept, [("run_l2", "frm-2", True), ("run_w2", "frm-2-worker", False)])
        self.assertTrue((self.root / "frm_2-formation.json").is_file())
        self.assertFalse((self.root / "frm_2-job.json").exists())
        summary = (self.root / "summary.md").read_text()
        self.assertIn("poll lost on frm_1", summary)
        self.assertIn("frm-2: failed", summary)

    def test_admit_node_pool_emits_single_job_targeting_pool_vs_fanout(self):
        admit = self.functions["admit"]
        sha_a, sha_b, sha_h = "a" * 40, "b" * 40, "c" * 40
        base_env = {
            "CANDIDATE": sha_a, "BASELINE": sha_b, "REFERENCE": "false",
            "BACKEND": "metal", "MODELS": "qwen35-4b", "NODES": "macmini-a,macmini-b",
            "SERVERS": "lanes1", "ROUNDS": "3", "TRACE": "false", "SPLIT": "false",
        }
        with (patch.dict(admit.__globals__, capture=lambda _: sha_h,
                         resolve=lambda ref: (ref, None, None), committed_at=lambda _: {sha_a: "t1", sha_b: "t2"}),
              patch.dict("os.environ", {**base_env, "NODE_POOL": "true"})):
            pool_dir = self.root / "pool"
            admit(pool_dir)
            pool_plan = read_json(pool_dir / "plan.json")
        self.assertTrue(pool_plan["node_pool"])
        self.assertEqual(len(pool_plan["jobs"]), 1)
        self.assertEqual(pool_plan["jobs"][0]["label"], "pool")
        self.assertEqual(pool_plan["jobs"][0]["spec"]["target"]["num_nodes"], 1)
        self.assertEqual(pool_plan["jobs"][0]["spec"]["target"]["nodes"], ["macmini-a", "macmini-b"])

        with (patch.dict(admit.__globals__, capture=lambda _: sha_h,
                         resolve=lambda ref: (ref, None, None), committed_at=lambda _: {sha_a: "t1", sha_b: "t2"}),
              patch.dict("os.environ", {**base_env, "NODE_POOL": "false"})):
            fan_dir = self.root / "fanout"
            admit(fan_dir)
            fan_plan = read_json(fan_dir / "plan.json")
        self.assertEqual([job["label"] for job in fan_plan["jobs"]], ["macmini-a", "macmini-b"])

    def test_book_machine_and_atomic_pool_or_selector_booking_and_release(self):
        from lib.jy_qualification import book_first_available, book_machine, release_booking

        pilot = Mock()
        pilot.api.side_effect = [
            {"id": "bkg_1", "node": "macmini-a"},
            {"id": "bkg_2", "node": "macmini-a"},
            {"id": "bkg_123", "node": "macmini-b"},
            {"id": "bkg_456", "node": "spark-2"},
            {},
            PilotHTTPError("/v1/bookings/bkg_123", 404, '{"error":"not_found"}'),
        ]
        book_machine(pilot, "macmini-a", 1800)
        self.assertEqual(pilot.api.call_args_list[0].args,
                         ("POST", "/v1/bookings", {"node": "macmini-a", "duration_s": 1800}))
        book_machine(pilot, "macmini-a", 1800, note="pin", require_available=True)
        self.assertEqual(pilot.api.call_args_list[1].args,
                         ("POST", "/v1/bookings",
                          {"node": "macmini-a", "duration_s": 1800, "require_available": True, "note": "pin"}))

        node, booking_id = book_first_available(
            pilot, ["macmini-a", "macmini-b", "macmini-a"], 3600, note="nightly")
        self.assertEqual((node, booking_id), ("macmini-b", "bkg_123"))
        self.assertEqual(pilot.api.call_args_list[2].args,
                         ("POST", "/v1/bookings", {
                             "duration_s": 3600,
                             "require_available": True,
                             "note": "nightly",
                             "nodes": ["macmini-a", "macmini-b"],
                         }))

        selector = {"os": {"family": "linux"}, "accelerator": {"backend": "cuda"}}
        node, booking_id = book_first_available(
            pilot, duration_s=7200, note="flex", selector=selector, prefer_node="spark-1")
        self.assertEqual((node, booking_id), ("spark-2", "bkg_456"))
        self.assertEqual(pilot.api.call_args_list[3].args,
                         ("POST", "/v1/bookings", {
                             "duration_s": 7200,
                             "require_available": True,
                             "note": "flex",
                             "selector": selector,
                             "prefer_node": "spark-1",
                         }))

        self.assertTrue(release_booking(pilot, "bkg_123"))
        self.assertFalse(release_booking(pilot, "bkg_123"))

        opt_out = Mock()
        opt_out.api.return_value = {"id": "bkg_opt", "node": "macmini-a"}
        book_first_available(opt_out, ["macmini-a"], 3600, require_available=False)
        self.assertEqual(opt_out.api.call_args.args[2]["require_available"], False)
        with self.assertRaises(ValueError):
            book_first_available(opt_out, [f"node-{i}" for i in range(33)], 3600)
        with self.assertRaises(ValueError):
            book_first_available(opt_out, ["macmini-a"], 3600, note="x" * 501)

        busy = Mock()
        busy.api.side_effect = PilotHTTPError(
            "/v1/bookings", 409,
            '{"error":"no_available_node","nodes":{"macmini-a":"booked","macmini-b":"busy"}}',
        )
        with self.assertRaisesRegex(RuntimeError, r"no node available.*macmini-a.*booked.*macmini-b.*busy"):
            book_first_available(busy, ["macmini-a", "macmini-b"], 3600)
        self.assertEqual(busy.api.call_count, 1)

        with self.assertRaises(ValueError):
            book_first_available(busy, nodes=[], duration_s=3600)
        with self.assertRaises(ValueError):
            book_first_available(busy, nodes="macmini-a", duration_s=3600)

    def test_dispatch_with_opt_in_booking_pins_booked_node_and_releases_on_completion(self):
        dispatch = self.functions["dispatch"]
        write_json(self.root / "plan.json", {
            "pull_requests": {},
            "jobs": [{
                "label": "pool",
                "spec": {
                    "target": {"executor": "lab", "num_nodes": 1, "nodes": ["macmini-a", "macmini-b"]},
                    "budget": {"max_duration_s": 18000, "grace_s": 300},
                },
            }],
        })
        pilot = Mock()
        pilot.api.side_effect = [
            {"id": "bkg_77", "node": "macmini-b"},
            {"id": "job_77", "status": "queued"},
            {},
        ]
        with (patch.dict(dispatch.__globals__, Pilot=lambda: pilot,
                         wait=Mock(return_value={"id": "job_77", "status": "succeeded"}),
                         collect=Mock(return_value="ok")),
              patch.dict("os.environ", {"BOOK": "true"})):
            dispatch(self.root)
        self.assertEqual(pilot.api.call_args_list[0].args, ("POST", "/v1/bookings", {
            "duration_s": 18300,
            "require_available": True,
            "note": "skippy-inference-performance-local-1-pool",
            "nodes": ["macmini-a", "macmini-b"],
        }))
        submitted_spec = pilot.api.call_args_list[1].args[2]["spec"]
        self.assertEqual(submitted_spec["target"]["nodes"], ["macmini-b"])
        self.assertEqual(pilot.api.call_args_list[2].args, ("DELETE", "/v1/bookings/bkg_77"))
        ledger = read_json(self.root / "jobs.json")
        self.assertEqual(ledger[0]["booking_id"], "bkg_77")

    def test_dispatch_with_booking_supports_selector_only_and_fallback_similar(self):
        dispatch = self.functions["dispatch"]
        selector = {"os": {"family": "macos"}, "accelerator": {"backend": "metal"}}

        # Unpinned selector-only job books by selector and pins returned host.
        sel_dir = self.root / "selector-only"
        sel_dir.mkdir()
        write_json(sel_dir / "plan.json", {
            "pull_requests": {},
            "jobs": [{
                "label": "any",
                "spec": {
                    "target": {"executor": "lab", "num_nodes": 1, "nodes": [], "selector": selector},
                    "budget": {"max_duration_s": 18000, "grace_s": 300},
                },
            }],
        })
        pilot = Mock()
        pilot.api.side_effect = [
            {"id": "bkg_sel", "node": "macmini-c"},
            {"id": "job_sel", "status": "queued"},
            {},
        ]
        with (patch.dict(dispatch.__globals__, Pilot=lambda: pilot,
                         wait=Mock(return_value={"id": "job_sel", "status": "succeeded"}),
                         collect=Mock(return_value="ok")),
              patch.dict("os.environ", {"BOOK": "true"})):
            dispatch(sel_dir)
        self.assertEqual(pilot.api.call_args_list[0].args, ("POST", "/v1/bookings", {
            "duration_s": 18300,
            "require_available": True,
            "note": "skippy-inference-performance-local-1-any",
            "selector": selector,
        }))
        self.assertEqual(pilot.api.call_args_list[1].args[2]["spec"]["target"]["nodes"], ["macmini-c"])
        self.assertEqual(pilot.api.call_args_list[2].args, ("DELETE", "/v1/bookings/bkg_sel"))
        self.assertEqual(read_json(sel_dir / "jobs.json")[0]["booking_id"], "bkg_sel")

        # BOOK_FALLBACK_SIMILAR=true on a single-node lane with selector sends selector + prefer_node.
        fb_dir = self.root / "fallback-similar"
        fb_dir.mkdir()
        write_json(fb_dir / "plan.json", {
            "pull_requests": {},
            "jobs": [{
                "label": "macmini-a",
                "spec": {
                    "target": {"executor": "lab", "num_nodes": 1, "nodes": ["macmini-a"], "selector": selector},
                    "budget": {"max_duration_s": 18000, "grace_s": 300},
                },
            }],
        })
        fb_pilot = Mock()
        fb_pilot.api.side_effect = [
            {"id": "bkg_fb", "node": "macmini-d"},
            {"id": "job_fb", "status": "queued"},
            {},
        ]
        with (patch.dict(dispatch.__globals__, Pilot=lambda: fb_pilot,
                         wait=Mock(return_value={"id": "job_fb", "status": "succeeded"}),
                         collect=Mock(return_value="ok")),
              patch.dict("os.environ", {"BOOK": "true", "BOOK_FALLBACK_SIMILAR": "true"})):
            dispatch(fb_dir)
        self.assertEqual(fb_pilot.api.call_args_list[0].args, ("POST", "/v1/bookings", {
            "duration_s": 18300,
            "require_available": True,
            "note": "skippy-inference-performance-local-1-macmini-a",
            "selector": selector,
            "prefer_node": "macmini-a",
        }))
        self.assertEqual(fb_pilot.api.call_args_list[1].args[2]["spec"]["target"]["nodes"], ["macmini-d"])
        self.assertEqual(fb_pilot.api.call_args_list[2].args, ("DELETE", "/v1/bookings/bkg_fb"))

        # Pool + selector forwards both `nodes` and `selector` so bookings never claim a host `POST /v1/jobs` rejects.
        pool_sel_dir = self.root / "pool-with-selector"
        pool_sel_dir.mkdir()
        sized_selector = {**selector, "memory": {"system_gib": {"min": 96}}}
        write_json(pool_sel_dir / "plan.json", {
            "pull_requests": {},
            "jobs": [{
                "label": "pool",
                "spec": {
                    "target": {"executor": "lab", "num_nodes": 1,
                               "nodes": ["macmini-64", "macmini-128"], "selector": sized_selector},
                    "budget": {"max_duration_s": 18000, "grace_s": 300},
                },
            }],
        })
        ps_pilot = Mock()
        ps_pilot.api.side_effect = [
            {"id": "bkg_ps", "node": "macmini-128"},
            {"id": "job_ps", "status": "queued"},
            {},
        ]
        with (patch.dict(dispatch.__globals__, Pilot=lambda: ps_pilot,
                         wait=Mock(return_value={"id": "job_ps", "status": "succeeded"}),
                         collect=Mock(return_value="ok")),
              patch.dict("os.environ", {"BOOK": "true"})):
            dispatch(pool_sel_dir)
        self.assertEqual(ps_pilot.api.call_args_list[0].args, ("POST", "/v1/bookings", {
            "duration_s": 18300,
            "require_available": True,
            "note": "skippy-inference-performance-local-1-pool",
            "nodes": ["macmini-64", "macmini-128"],
            "selector": sized_selector,
        }))
        self.assertEqual(ps_pilot.api.call_args_list[1].args[2]["spec"]["target"]["nodes"], ["macmini-128"])
        self.assertEqual(ps_pilot.api.call_args_list[2].args, ("DELETE", "/v1/bookings/bkg_ps"))

        root = Path(__file__).resolve().parents[2]
        perf_wf = (root / ".github/workflows/inference-performance.yml").read_text(encoding="utf-8")
        nightly_wf = (root / ".github/workflows/inference-performance-nightly.yml").read_text(encoding="utf-8")
        self.assertIn("BOOK: ${{ inputs.book }}", perf_wf)
        self.assertIn("book: ${{ inputs.book || false }}", nightly_wf)


if __name__ == "__main__":
    unittest.main()
