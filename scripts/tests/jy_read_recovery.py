"""Offline regressions for transient JY reads during native qualification."""

import io
import json
import socket
import ssl
import unittest
from http.client import IncompleteRead, RemoteDisconnected
from pathlib import Path
from runpy import run_path
from tempfile import TemporaryDirectory
from urllib.error import HTTPError, URLError
from unittest.mock import Mock, call, patch

from lib import jy_qualification
from lib.inference_outcome import INFRASTRUCTURE, InfrastructureError, classify
from lib.jy_qualification import Pilot, PilotHTTPError


class ReadRecoveryTests(unittest.TestCase):
    path = "/v1/jobs/job_test"

    def setUp(self):
        self.pilot = Pilot()
        self.auth = self.enterContext(patch.object(self.pilot, "auth", return_value="test-credential"))
        self.sleep = self.enterContext(patch.object(jy_qualification.time, "sleep"))
        self.enterContext(patch.object(jy_qualification.sys, "stderr", io.StringIO()))

    def test_transient_disconnect_timeout_and_partial_reads_recover(self):
        for error in (RemoteDisconnected("connection closed"), ConnectionResetError(), TimeoutError(),
                      IncompleteRead(b"{", 10), URLError(ConnectionResetError()), URLError(TimeoutError()),
                      ssl.SSLEOFError(), URLError(ssl.SSLEOFError()),
                      socket.gaierror(socket.EAI_AGAIN, "lookup interrupted"), URLError(socket.gaierror(socket.EAI_AGAIN, "lookup interrupted"))):
            with self.subTest(error=type(error).__name__), \
                    patch.object(self.pilot.opener, "open",
                                 side_effect=[error, io.BytesIO(b'{"status":"running"}')]) as send:
                self.assertEqual(self.pilot.api("GET", self.path), {"status": "running"})
                self.assertEqual(send.call_count, 2)
                self.assertTrue(all(item.args[0].method == "GET" for item in send.call_args_list))

    def test_transient_http_responses_recover(self):
        for status in (408, 429, 500, 502, 503, 504):
            error = HTTPError("https://pilot.jianyang.cloud" + self.path, status, "Unavailable", {},
                              io.BytesIO(b"temporary failure"))
            with self.subTest(status=status), patch.object(self.pilot.opener, "open",
                    side_effect=[error, io.BytesIO(b'{"status":"running"}')]) as send:
                self.assertEqual(self.pilot.api("GET", self.path), {"status": "running"})
                self.assertEqual(send.call_count, 2)

    def test_http_error_retains_ray_id_for_log_correlation(self):
        error = HTTPError("https://pilot.jianyang.cloud" + self.path, 500, "Unavailable",
                          {"CF-Ray": "test-ray"}, io.BytesIO(b"temporary failure"))
        with patch.object(self.pilot.opener, "open", side_effect=error):
            with self.assertRaisesRegex(PilotHTTPError, r"^JY HTTP 500: temporary failure \(Cloudflare Ray test-ray\)$"):
                self.pilot.request("GET", self.path)

    def test_persistent_disconnect_stops_after_four_attempts(self):
        with patch.object(self.pilot.opener, "open", side_effect=RemoteDisconnected("still down")) as send:
            with self.assertRaisesRegex(RemoteDisconnected, "still down"):
                self.pilot.api("GET", self.path)
        self.assertEqual(send.call_count, 4)
        self.assertEqual(self.sleep.call_args_list, [call(1), call(2), call(4)])
        self.auth.assert_called_once()

    def test_deadline_caps_request_timeout_and_prevents_retry_after_expiry(self):
        with patch.object(jy_qualification.time, "monotonic", side_effect=[10, 10, 14]), \
                patch.object(self.pilot.opener, "open", side_effect=TimeoutError()) as send:
            with self.assertRaises(TimeoutError):
                self.pilot.api("GET", self.path, status_deadline=15)
        self.assertEqual(send.call_args.kwargs["timeout"], 5)
        send.assert_called_once()
        self.sleep.assert_not_called()

    def test_expired_deadline_sends_no_request(self):
        with patch.object(jy_qualification.time, "monotonic", return_value=15), \
                patch.object(self.pilot.opener, "open") as send:
            with self.assertRaisesRegex(TimeoutError, "deadline expired"):
                self.pilot.api("GET", self.path, status_deadline=15)
        send.assert_not_called()

    def test_retry_request_uses_remaining_budget(self):
        self.enterContext(patch.object(jy_qualification.random, "uniform", return_value=0))
        with patch.object(jy_qualification.time, "monotonic", side_effect=[10, 10, 11, 12]), \
                patch.object(self.pilot.opener, "open", side_effect=[TimeoutError(),
                             io.BytesIO(b'{"status":"running"}')]) as send:
            self.assertEqual(self.pilot.api("GET", self.path, status_deadline=15), {"status": "running"})
        self.assertEqual([item.kwargs["timeout"] for item in send.call_args_list], [5, 3])
        self.sleep.assert_called_once_with(1)

    def test_permanent_errors_fail_immediately(self):
        errors = [HTTPError("https://pilot.jianyang.cloud" + self.path, status, "Permanent", {},
                            io.BytesIO(b"permanent failure")) for status in (400, 403, 404, 409)]
        errors += [URLError(ssl.SSLCertVerificationError("invalid certificate")), URLError(ssl.SSLError()),
                   URLError(socket.gaierror(socket.EAI_NONAME, "name not found")), URLError("bad URL"), ValueError("invalid response")]
        for error in errors:
            with self.subTest(error=error), patch.object(self.pilot.opener, "open", side_effect=error) as send:
                with self.assertRaises((PilotHTTPError, URLError, ValueError)):
                    self.pilot.api("GET", self.path)
                send.assert_called_once()
        self.sleep.assert_not_called()

    def test_overloaded_control_plane_retry_after_is_honoured(self):
        overloaded = HTTPError("https://pilot.jianyang.cloud" + self.path, 503, "Overloaded",
                               {"Retry-After": "12"}, io.BytesIO(b'{"error":"database_overloaded"}'))
        with patch.object(self.pilot.opener, "open",
                          side_effect=[overloaded, io.BytesIO(b'{"status":"running"}')]):
            self.assertEqual(self.pilot.api("GET", self.path), {"status": "running"})
        self.assertEqual(self.sleep.call_args_list, [call(12.0)])

    def test_status_read_honours_retry_after_above_the_backoff_ceiling(self):
        self.use_fake_clock()
        overloaded = HTTPError("https://pilot.jianyang.cloud" + self.path, 503, "Overloaded",
                               {"Retry-After": "45"}, io.BytesIO(b'{}'))
        with patch.object(self.pilot.opener, "open",
                          side_effect=[overloaded, io.BytesIO(b'{"status":"running"}')]):
            self.assertEqual(self.pilot.api("GET", self.path, status_deadline=100), {"status": "running"})
        self.sleep.assert_called_once_with(45)

    def test_expired_session_signs_in_again_once(self):
        expired = [HTTPError("https://pilot.jianyang.cloud" + self.path, 401, "Expired", {},
                             io.BytesIO(b"expired")) for _ in range(2)]
        with patch.object(self.pilot.opener, "open",
                          side_effect=[expired[0], io.BytesIO(b'{"status":"running"}')]) as send:
            self.assertEqual(self.pilot.api("GET", self.path), {"status": "running"})
        self.assertEqual(send.call_count, 2)
        self.assertEqual(self.auth.call_count, 2)
        self.auth.reset_mock()
        with patch.object(self.pilot.opener, "open", side_effect=expired) as send:
            with self.assertRaisesRegex(PilotHTTPError, "HTTP 401"):
                self.pilot.api("GET", self.path)
        self.assertEqual(send.call_count, 2)
        self.sleep.assert_not_called()

    def test_replayable_launch_and_cancel_recover_from_transient_errors(self):
        unavailable = HTTPError("https://pilot.jianyang.cloud", 500, "Unavailable", {},
                                io.BytesIO(b'{"error":"internal"}'))
        for path in ("/v1/repos/skippy/templates/inference-split/launch", "/v1/formations/frm_test/cancel"):
            body = {"idempotency_key": "fixture"}
            with self.subTest(path=path), patch.object(
                    self.pilot.opener, "open",
                    side_effect=[unavailable, RemoteDisconnected("lost"), io.BytesIO(b'{"job_id":"job_a"}')]) as send:
                self.assertEqual(self.pilot.api("POST", path, body, replayable=True), {"job_id": "job_a"})
                self.assertEqual(send.call_count, 3)
                self.assertEqual({item.args[0].data for item in send.call_args_list},
                                 {json.dumps(body).encode()})

    def test_launch_cancel_and_authentication_are_not_replayed(self):
        for path in ("/v1/repos/skippy/templates/inference-split/launch", "/v1/formations/frm_test/cancel"):
            with self.subTest(path=path), \
                    patch.object(self.pilot.opener, "open", side_effect=RemoteDisconnected("write interrupted")) as send:
                with self.assertRaises(RemoteDisconnected):
                    self.pilot.api("POST", path, {})
                send.assert_called_once()
        self.auth.side_effect = RemoteDisconnected("authentication interrupted")
        with patch.object(self.pilot, "request") as send:
            with self.assertRaisesRegex(RemoteDisconnected, "authentication interrupted"):
                self.pilot.api("GET", self.path)
            send.assert_not_called()
        self.sleep.assert_not_called()

    def dispatch(self):
        dispatch = run_path(str(Path(__file__).resolve().parents[1] / "inference-dispatch.py"))["dispatch"]
        row = {"id": "model-split", "model": "Fixture/Model", "mode": "split"}
        launch = Mock(return_value={"job_id": "job_test"})
        cleanup = Mock()
        return dispatch, {"plan": Mock(return_value={"rows": [row]}), "launch": launch, "cancel": cleanup,
                          "verify_split_peer": Mock()}

    def use_fake_clock(self):
        clock = [0.0]

        def advance(seconds):
            clock[0] += seconds

        self.sleep.side_effect = advance
        self.enterContext(patch.object(jy_qualification.time, "monotonic", side_effect=lambda: clock[0]))
        self.enterContext(patch.object(jy_qualification.random, "uniform", return_value=0))
        return advance

    def test_pollers_honour_retry_after_across_the_inner_burst_boundary(self):
        scripts = Path(__file__).resolve().parents[1]
        qualification_wait = run_path(str(scripts / "inference-dispatch.py"))["wait"]
        performance_wait = run_path(str(scripts / "inference-performance.py"))["wait"]
        sha = "a" * 40
        succeeded = {"status": "succeeded", "repo_rev": sha}
        for kind, wait in (
            ("qualification", lambda path, deadline: qualification_wait(
                self.pilot, "job_test", "model-standalone", sha, path, deadline)),
            ("performance", lambda path, deadline: performance_wait(self.pilot, "job_test", path, deadline)),
        ):
            for deadline in (310, 400):
                with self.subTest(kind=kind, deadline=deadline), TemporaryDirectory() as tmp:
                    advance = self.use_fake_clock()
                    requests = []

                    def respond(*args, **kwargs):
                        requests.append(jy_qualification.time.monotonic())
                        if len(requests) == 1:
                            advance(280)
                            raise PilotHTTPError(self.path, 503, "Overloaded", retry_after=45)
                        return succeeded

                    with patch.object(self.pilot, "request", side_effect=respond):
                        if deadline == 310:
                            with self.assertRaisesRegex(RuntimeError, "deadline|timed out"):
                                wait(Path(tmp), deadline)
                            self.assertEqual(requests, [0])
                            self.assertEqual(jy_qualification.time.monotonic(), deadline)
                        else:
                            self.assertEqual(wait(Path(tmp), deadline), succeeded)
                            self.assertEqual(requests, [0, 325])

    def test_polling_tls_eof_does_not_cancel_or_relaunch_native_formation(self):
        sha = "a" * 40
        succeeded = {"status": "succeeded", "repo_rev": sha, "formation_id": "frm_test"}
        replies = [URLError(ssl.SSLEOFError()), io.BytesIO(b'{"status":"running"}'),
                   io.BytesIO(json.dumps(succeeded).encode()), io.BytesIO(b'{"status":"succeeded","members":[]}')]
        with TemporaryDirectory() as tmp, patch.object(self.pilot.opener, "open", side_effect=replies) as send:
            dispatch, mocks = self.dispatch()
            with patch.dict(dispatch.__globals__, mocks):
                dispatch(self.pilot, "nightly", sha, Path(tmp), "model-split")
            mocks["launch"].assert_called_once()
            mocks["cancel"].assert_not_called()
            self.assertTrue(all(item.args[0].method == "GET" for item in send.call_args_list))
            self.assertEqual(json.loads((Path(tmp) / "model-split-formation.json").read_text()),
                             {"status": "succeeded", "members": []})

    def test_status_survives_beyond_one_retry_burst_for_a_whole_formation(self):
        self.use_fake_clock()
        sha = "a" * 40
        succeeded = {"status": "succeeded", "repo_rev": sha, "formation_id": "frm_test"}
        errors = [TimeoutError() for _ in range(7)]
        errors += [HTTPError("https://pilot.jianyang.cloud" + self.path, 500, "Unavailable",
                             {"CF-Ray": "test-ray"}, io.BytesIO(b"D1 unavailable"))]
        replies = [*errors, io.BytesIO(json.dumps(succeeded).encode()),
                   io.BytesIO(b'{"status":"running","members":[]}'),
                   io.BytesIO(json.dumps(succeeded).encode()),
                   io.BytesIO(b'{"status":"succeeded","members":[]}')]
        with TemporaryDirectory() as tmp, patch.object(self.pilot.opener, "open", side_effect=replies) as send:
            dispatch, mocks = self.dispatch()
            with patch.dict(dispatch.__globals__, mocks):
                dispatch(self.pilot, "release", sha, Path(tmp), "model-split")
            mocks["launch"].assert_called_once()
            mocks["cancel"].assert_not_called()
            self.assertEqual([item.args[0] for item in self.sleep.call_args_list], [1, 2, 4, 8, 16, 30, 30, 30, 5])
            paths = [item.args[0].selector for item in send.call_args_list]
            self.assertEqual(paths, [self.path] * 9 + ["/v1/formations/frm_test", self.path,
                                                     "/v1/formations/frm_test"])

    def test_status_respects_the_shorter_qualification_deadline(self):
        self.use_fake_clock()
        with patch.object(self.pilot.opener, "open", side_effect=TimeoutError("still down")) as send:
            with self.assertRaises(TimeoutError):
                self.pilot.api("GET", self.path, status_deadline=2)
        self.assertEqual([item.kwargs["timeout"] for item in send.call_args_list], [2, 1])

    def test_truncated_json_recovers_on_reads_replayable_sends_and_auth(self):
        truncated = b'{"status":"run'
        with patch.object(self.pilot.opener, "open",
                          side_effect=[io.BytesIO(truncated), io.BytesIO(b'{"status":"running"}')]) as send:
            self.assertEqual(self.pilot.api("GET", self.path), {"status": "running"})
            self.assertEqual(send.call_count, 2)
        with patch.object(self.pilot.opener, "open",
                          side_effect=[io.BytesIO(truncated), io.BytesIO(b'{"job_id":"job_a"}')]) as send:
            self.assertEqual(self.pilot.api("POST", "/v1/repos/skippy/templates/inference-split/launch",
                                            {"idempotency_key": "fixture"}, replayable=True),
                             {"job_id": "job_a"})
            self.assertEqual(send.call_count, 2)
        with patch.object(self.pilot.opener, "open", return_value=io.BytesIO(truncated)) as send:
            with self.assertRaises(json.JSONDecodeError):
                self.pilot.api("POST", "/v1/repos/skippy/templates/inference-split/launch", {})
            send.assert_called_once()
        auth_pilot = Pilot()
        with patch.dict("os.environ", {"JIANYANG_INFERENCE_SSH_KEY": "fixture"}), \
                patch.object(auth_pilot, "sign_in",
                             side_effect=[json.JSONDecodeError("Unterminated string", truncated.decode(), 11),
                                          "token"]) as sign_in:
            self.assertEqual(auth_pilot.auth(), "token")
            self.assertEqual(sign_in.call_count, 2)

    def test_exhausted_truncated_json_classifies_as_infrastructure(self):
        self.sleep.reset_mock()
        with patch.object(self.pilot.opener, "open",
                          side_effect=lambda *_, **__: io.BytesIO(b'{"status":')) as send:
            with self.assertRaises(json.JSONDecodeError) as ctx:
                self.pilot.api("GET", self.path)
        self.assertEqual(send.call_count, 4)
        self.assertEqual(self.sleep.call_args_list, [call(1), call(2), call(4)])
        self.assertEqual(classify(ctx.exception), INFRASTRUCTURE)
        self.assertEqual(classify(ssl.SSLEOFError()), INFRASTRUCTURE)
        self.assertEqual(classify(socket.gaierror(socket.EAI_AGAIN, "lookup interrupted")), INFRASTRUCTURE)
        self.use_fake_clock()
        with TemporaryDirectory() as tmp, \
                patch("sys.stdout", io.StringIO()), \
                patch.object(self.pilot.opener, "open",
                             side_effect=lambda *_, **__: io.BytesIO(b'{"job_id":')):
            dispatch, mocks = self.dispatch()
            mocks.pop("launch")
            mocks["plan"] = Mock(return_value={"rows": [{"id": "model-standalone", "model": "Fixture/Model",
                                                         "mode": "standalone"}]})
            with patch.dict(dispatch.__globals__, mocks):
                with self.assertRaisesRegex(InfrastructureError, "timed out waiting for placement"):
                    dispatch(self.pilot, "pr", "a" * 40, Path(tmp), "model-standalone")
            self.assertEqual(json.loads((Path(tmp) / "outcome.json").read_text())["outcome"], INFRASTRUCTURE)
            self.assertEqual(json.loads((Path(tmp) / "jobs.json").read_text()), [])

    def test_exhausted_polling_still_cancels_the_native_job(self):
        self.use_fake_clock()
        with TemporaryDirectory() as tmp, \
                patch.object(self.pilot.opener, "open", side_effect=RemoteDisconnected("still down")) as send, \
                patch.object(jy_qualification, "STATUS_READ_BUDGET", 8):
            dispatch, mocks = self.dispatch()
            with patch.dict(dispatch.__globals__, mocks):
                # The job may still be running: keep reading until the leg's
                # deadline, then end unjudged rather than as a failure.
                with self.assertRaisesRegex(InfrastructureError, "timed out"):
                    dispatch(self.pilot, "nightly", "a" * 40, Path(tmp), "model-split")
            self.assertGreater(send.call_count, 4)
            self.assertEqual(json.loads((Path(tmp) / "outcome.json").read_text())["outcome"],
                             "infrastructure")
            mocks["launch"].assert_called_once()
            mocks["cancel"].assert_called_once_with(self.pilot, Path(tmp) / "jobs.json")
            self.assertEqual(json.loads((Path(tmp) / "jobs.json").read_text()), ["job_test"])


if __name__ == "__main__":
    unittest.main()
