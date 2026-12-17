"""Tell lab infrastructure failures apart from candidate failures in each leg.

A qualification leg ends in one of three ways:

- ``passed``: the native job succeeded and its evidence verified.
- ``failed``: the candidate ran and failed, or its evidence did not verify.
  Only this outcome can say that inference regressed.
- ``infrastructure``: the lab could not run or report the candidate at all
  (control plane errors, sign-in, placement, blocked or expired jobs). The
  candidate is unjudged. These legs are retried and never count as a pass.
"""

import json
from http.client import IncompleteRead
from urllib.error import URLError

from .ci_artifacts import write_json
from .jy_qualification import PilotHTTPError

PASSED, FAILED, INFRASTRUCTURE = "passed", "failed", "infrastructure"


class InfrastructureError(RuntimeError):
    """The lab could not run or report this leg; the candidate is unjudged."""


def classify(error):
    # An interrupted controller (cancellation, job timeout) judged nothing.
    if isinstance(error, (KeyboardInterrupt, InfrastructureError, PilotHTTPError,
                          ConnectionError, TimeoutError, IncompleteRead, URLError,
                          json.JSONDecodeError)):
        return INFRASTRUCTURE
    return FAILED


def record(output, sha, configuration, outcome, reason=None):
    write_json(output / "outcome.json", {
        "schema_version": 1, "source_sha": sha, "configuration": configuration,
        "outcome": outcome, "reason": None if reason is None else str(reason)[:2048],
    })
