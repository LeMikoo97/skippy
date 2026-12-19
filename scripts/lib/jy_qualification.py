"""JY submitter authentication and native qualification API requests."""

import json
import os
import random
import re
import socket
import ssl
import sys
import tempfile
import time
from http.client import IncompleteRead
from itertools import count
from pathlib import Path
from urllib.error import HTTPError, URLError
from urllib.request import HTTPRedirectHandler, Request, build_opener

from .ci_process import capture

ORIGIN = "https://pilot.jianyang.cloud"
QUEUED_PR_SPLIT_TEMPLATE = "inference-pr-split-queued"
SPARK_NETWORKS = {"james-lab", "dan-lab"}
READ_ATTEMPTS = 4
STATUS_READ_BUDGET = 300
# Signing in is replayable: every attempt asks for a fresh nonce. A control
# plane outage must not fail a leg before it has dispatched or cleaned up.
AUTH_BUDGET = 600
TRANSIENT_HTTP_STATUSES = {408, 429, 500, 502, 503, 504}


def transient(error):
    """Whether a failed JY request may succeed if sent again unchanged."""
    if isinstance(error, PilotHTTPError):
        return error.status in TRANSIENT_HTTP_STATUSES
    if isinstance(error, URLError):
        error = error.reason
    if isinstance(error, socket.gaierror):
        return error.errno == socket.EAI_AGAIN
    return isinstance(error, (ConnectionError, TimeoutError, IncompleteRead, ssl.SSLEOFError,
                              json.JSONDecodeError))


def backoff(attempt, error=None):
    delay = min(30, 2 ** min(attempt, 5)) + random.uniform(0, 1)
    return max(delay, getattr(error, "retry_after", None) or 0)


class PilotHTTPError(RuntimeError):
    def __init__(self, path, status, detail, ray=None, retry_after=None):
        context = f" (Cloudflare Ray {ray})" if ray else ""
        super().__init__(f"JY HTTP {status}: {detail}{context}")
        self.path = path
        self.status = status
        self.retry_after = retry_after


CONTROL_ERRORS = (ConnectionError, TimeoutError, IncompleteRead, URLError, ssl.SSLEOFError,
                  socket.gaierror, PilotHTTPError, json.JSONDecodeError)


def retry_after(headers):
    """Seconds an overloaded JY asked clients to wait (503 Retry-After), capped."""
    try:
        return min(60.0, max(0.0, float((headers or {}).get("Retry-After"))))
    except (TypeError, ValueError):
        return None


class RejectRedirects(HTTPRedirectHandler):
    def redirect_request(self, req, fp, code, msg, headers, newurl):
        return None


class Pilot:
    def __init__(self):
        self.opener = build_opener(RejectRedirects())
        self.session = None

    def request(self, method, path, body=None, token=None, timeout=60):
        if not path.startswith("/v1/") or re.search(r"[\r\n]", path):
            raise ValueError("invalid API path")
        headers = {
            "Content-Type": "application/json",
            "User-Agent": "skippy-inference-ci/1.0",
        }
        if token is not None:
            if not token or re.search(r"[\r\n]", token):
                raise ValueError("invalid API credential")
            headers["Authorization"] = "Bearer " + token
        data = json.dumps(body).encode("utf-8") if body is not None else None
        request = Request(ORIGIN + path, data=data, headers=headers, method=method)
        try:
            with self.opener.open(request, timeout=timeout) as response:
                result = response.read(16 * 1024 * 1024 + 1)
        except HTTPError as error:
            detail = (error.read(65536).decode("utf-8", errors="replace")
                      if not path.startswith("/v1/auth/") else f"{path} authentication request failed")
            ray = error.headers.get("CF-Ray") if error.headers is not None else None
            raise PilotHTTPError(path, error.code, detail, ray, retry_after(error.headers)) from None
        if len(result) > 16 * 1024 * 1024:
            raise ValueError("JY response exceeded capture limit")
        return json.loads(result)

    def auth(self):
        if "JIANYANG_API_KEY" in os.environ:
            return os.environ["JIANYANG_API_KEY"]
        if self.session and time.monotonic() - self.session[0] < 1800:
            return self.session[1]
        until = time.monotonic() + AUTH_BUDGET
        for attempt in count():
            try:
                return self.sign_in()
            except CONTROL_ERRORS as error:
                delay = backoff(attempt, error)
                if not transient(error) or time.monotonic() + delay >= until:
                    raise
                status = f"HTTP {error.status}" if isinstance(error, PilotHTTPError) else type(error).__name__
                print(f"Retrying JY sign-in after {status} in {delay:.1f}s", file=sys.stderr)
                time.sleep(delay)

    def sign_in(self):
        private = os.environ["JIANYANG_INFERENCE_SSH_KEY"].replace("\r\n", "\n").strip()
        if not private:
            raise ValueError("JIANYANG_INFERENCE_SSH_KEY is empty")
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            key, public, nonce = (root / name for name in ("key", "key.pub", "nonce"))
            fd = os.open(key, os.O_WRONLY | os.O_CREAT | os.O_EXCL, 0o600)
            with os.fdopen(fd, "wb") as stream:
                stream.write((private + "\n").encode("utf-8"))
            public.write_text(capture(["ssh-keygen", "-y", "-f", str(key)]), encoding="utf-8")
            fingerprint = capture(["ssh-keygen", "-lf", str(public)]).split()[1]
            challenge = self.request("POST", "/v1/auth/challenge", {}, timeout=30)
            if challenge["namespace"] != "jianyang":
                raise ValueError("unexpected SSH signature namespace")
            nonce.write_bytes(challenge["nonce"].encode("utf-8"))
            capture(["ssh-keygen", "-Y", "sign", "-f", str(key), "-n", "jianyang", str(nonce)])
            signature = nonce.with_suffix(".sig").read_text(encoding="utf-8")
            session = self.request("POST", "/v1/auth/login", {
                "nonce": challenge["nonce"], "fingerprint": fingerprint, "signature": signature,
            }, timeout=30)
        if session["role"] != "submitter":
            raise ValueError("inference automation requires a submitter key")
        self.session = (time.monotonic(), session["api_key"])
        return self.session[1]

    def api(self, method, path, body=None, *, status_deadline=None, replayable=False):
        # Status reads for already-launched work may outlast one retry burst.
        # Other API calls keep their existing retry and cleanup budgets.
        # `replayable` marks a POST that JY applies at most once: a launch with
        # an idempotency key, or a cancel. Those are retried like reads.
        retry_until = (min(status_deadline, time.monotonic() + STATUS_READ_BUDGET)
                       if status_deadline is not None else None)
        token = self.auth()
        signed_in_again = False
        for attempt in count():
            timeout = min(60, retry_until - time.monotonic()) if retry_until is not None else 60
            if timeout <= 0:
                raise TimeoutError(f"JY status read deadline expired for {path}")
            try:
                return self.request(method, path, body, token, timeout=timeout)
            except CONTROL_ERRORS as error:
                # An expired session is renewed once; the key never changes.
                if (isinstance(error, PilotHTTPError) and error.status == 401
                        and not signed_in_again and "JIANYANG_API_KEY" not in os.environ):
                    signed_in_again = True
                    self.session = None
                    token = self.auth()
                    continue
                # Only replay idempotent requests. Other POSTs and permanent
                # errors fail immediately.
                if (method != "GET" and not replayable) or not transient(error):
                    raise
                advised = getattr(error, "retry_after", None) or 0
                delay = 2 ** min(attempt, 5)
                if retry_until is None:
                    delay = max(delay, advised)
                    if attempt >= READ_ATTEMPTS - 1:
                        raise
                else:
                    delay = max(min(30, delay), advised) + random.uniform(0, 1)
                    if time.monotonic() + delay >= retry_until:
                        raise
                status = f"HTTP {error.status}" if isinstance(error, PilotHTTPError) else type(error).__name__
                print(f"Retrying JY {method} {path} after {status} in {delay:.1f}s", file=sys.stderr)
                time.sleep(delay)


def spark_candidates(inventory, runner):
    """Return Spark identities without prefiltering temporary scheduler occupancy."""
    for entry in inventory["agents"]:
        identifier, node = entry.get("id"), entry.get("node")
        if (entry.get("network") in SPARK_NETWORKS
                and (entry.get("host") or {}).get("gpu") == "NVIDIA GB10"
                and isinstance(identifier, str) and identifier and identifier not in runner
                and isinstance(node, str) and re.fullmatch(r"[a-zA-Z0-9_-]{1,64}", node)):
            yield entry


def placement(inventory, runner, attempt, source):
    def pair(allow_owned):
        networks = {}
        for entry in spark_candidates(inventory, runner):
            runs = entry.get("active_runs")
            if (entry.get("online") is not True or entry.get("enabled") is not True
                    or entry.get("drain") is not False or not isinstance(runs, list)):
                continue
            if runs and (not allow_owned or not all(owned_run(run) for run in runs)):
                continue
            networks.setdefault(entry["network"], set()).add(entry["node"])
        groups = [sorted(nodes) for _, nodes in sorted(networks.items()) if len(nodes) >= 2]
        if groups:
            nodes = groups[attempt % len(groups)]
            index = (attempt // len(groups)) % len(nodes)
            return nodes[index], nodes[(index + 1) % len(nodes)]
        return None

    def owned_run(run):
        name = run.get("job_name")
        return (isinstance(name, str) and name.startswith("skippy-inference-")
                and f"-{source[:12]}" in name)

    result = pair(False) or pair(True)
    if result is None:
        raise ValueError("fewer than two idle Sparks on one network available")
    return result


BOOKING_NODE = re.compile(r"[A-Za-z0-9._-]{1,64}")
BOOKING_ID = re.compile(r"[A-Za-z0-9_-]{1,128}")
MAX_BOOKING_NODES = 32
MAX_BOOKING_NOTE_LEN = 500


def book_machine(pilot, node, duration_s, note=None, *, require_available=False):
    """Reserve one JY node via POST /v1/bookings and return the booking record."""
    if not isinstance(node, str) or not BOOKING_NODE.fullmatch(node):
        raise ValueError(f"invalid JY node for booking: {node!r}")
    if type(duration_s) is not int or duration_s <= 0:
        raise ValueError("booking duration_s must be a positive integer")
    if type(require_available) is not bool:
        raise ValueError("booking require_available must be true or false")
    body = {"node": node, "duration_s": duration_s}
    if require_available:
        body["require_available"] = True
    if note is not None:
        if not isinstance(note, str) or not note.strip() or len(note) > MAX_BOOKING_NOTE_LEN:
            raise ValueError("booking note must be a non-empty string of at most 500 characters")
        body["note"] = note
    return pilot.api("POST", "/v1/bookings", body)


def book_first_available(pilot, nodes=None, duration_s=None, note=None, *,
                         selector=None, prefer_node=None, require_available=True):
    """Reserve one available JY node atomically via POST /v1/bookings, returning (node, booking_id)."""
    if type(duration_s) is not int or duration_s <= 0:
        raise ValueError("booking duration_s must be a positive integer")
    if type(require_available) is not bool:
        raise ValueError("booking require_available must be true or false")
    candidates = []
    if nodes is not None:
        if isinstance(nodes, (str, bytes)):
            raise ValueError("booking nodes must be an iterable of node names, not a string")
        seen = set()
        for node in nodes:
            if not isinstance(node, str) or not BOOKING_NODE.fullmatch(node):
                raise ValueError(f"invalid JY node for booking: {node!r}")
            if node not in seen:
                seen.add(node)
                candidates.append(node)
    if len(candidates) > MAX_BOOKING_NODES:
        raise ValueError(f"booking nodes pool supports at most {MAX_BOOKING_NODES} nodes")
    if selector is not None and not isinstance(selector, dict):
        raise ValueError("booking selector must be a JSON object")
    if not candidates and not selector:
        raise ValueError("at least one node or a non-empty selector is required to acquire a booking")
    if prefer_node is not None and (not isinstance(prefer_node, str) or not BOOKING_NODE.fullmatch(prefer_node)):
        raise ValueError(f"invalid JY prefer_node for booking: {prefer_node!r}")
    if note is not None and (not isinstance(note, str) or not note.strip() or len(note) > MAX_BOOKING_NOTE_LEN):
        raise ValueError("booking note must be a non-empty string of at most 500 characters")
    body = {"duration_s": duration_s, "require_available": require_available}
    if note is not None:
        body["note"] = note
    if candidates:
        body["nodes"] = candidates
    if selector:
        body["selector"] = selector
    if prefer_node is not None:
        body["prefer_node"] = prefer_node
    try:
        created = pilot.api("POST", "/v1/bookings", body)
    except PilotHTTPError as error:
        if error.status in (404, 409):
            target = ", ".join(candidates) if candidates else "selector"
            raise RuntimeError(f"no node available to book ({target}): {error}") from None
        raise
    booked_node = created.get("node") if isinstance(created, dict) else None
    booking_id = created.get("id") if isinstance(created, dict) else None
    if not isinstance(booked_node, str) or not BOOKING_NODE.fullmatch(booked_node):
        raise ValueError(f"JY booking response missing valid node: {booked_node!r}")
    if not isinstance(booking_id, str) or not BOOKING_ID.fullmatch(booking_id):
        raise ValueError(f"JY booking response missing valid id for {booked_node!r}")
    return booked_node, booking_id


def release_booking(pilot, booking_id):
    """Release a JY machine booking via DELETE /v1/bookings/{id}, ignoring already-released 404s."""
    if not isinstance(booking_id, str) or not BOOKING_ID.fullmatch(booking_id):
        raise ValueError(f"invalid JY booking id: {booking_id!r}")
    try:
        pilot.api("DELETE", f"/v1/bookings/{booking_id}", replayable=True)
    except PilotHTTPError as error:
        if error.status == 404 or (error.status == 409 and "already" in str(error).lower()):
            return False
        raise
    return True
