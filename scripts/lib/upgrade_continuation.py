"""Carry an open upgrade PR's repairs onto the protected base without losing main changes."""

import json
import re
import subprocess

from .upgrade_source import PIN, check_changes, git, validate_sha


def continuation(value):
    if not value:
        return None
    record = json.loads(value)
    if (not isinstance(record, dict)
            or set(record) != {"number", "branch", "head", "url", "upstream_sha"}
            or type(record["number"]) is not int or record["number"] <= 0
            or record["url"] != f"https://github.com/Mesh-LLM/skippy/pull/{record['number']}"
            or not re.fullmatch(r"automation/llama-[0-9a-f]{12}", record["branch"])):
        raise ValueError("invalid continuing upgrade PR identity")
    validate_sha(record["head"])
    validate_sha(record["upstream_sha"])
    return record


def seed(checkout, record, diagnostics):
    """Three-way merge the pinned PR locally; leave conflicts for bounded repair."""
    base, head = git(checkout, "rev-parse", "HEAD"), record["head"]
    # The initial clone's origin is the protected, full-history local checkout.
    # Fetching the exact observed object never follows a moving branch tip.
    git(checkout, "fetch", "--no-tags", "origin", head)
    if git(checkout, "show", f"{head}:{PIN}") != record["upstream_sha"]:
        raise ValueError("continuing PR pin differs from the resolved snapshot")
    common = git(checkout, "merge-base", base, head)
    check_changes(checkout, common, head)
    diagnostics.mkdir(parents=True, exist_ok=True)
    (diagnostics / "continuation.json").write_text(json.dumps(record, indent=2) + "\n")
    # Preserve the old commits with no prerequisites before any branch replacement.
    git(checkout, "branch", "upgrade-previous", head)
    recovery = diagnostics / "recovery"
    recovery.mkdir(exist_ok=True)
    (recovery / "continuation.json").write_text(json.dumps(record, indent=2) + "\n")
    git(checkout, "bundle", "create", str(recovery / "previous-pr.bundle"), "upgrade-previous")
    conflicts = False
    try:
        git(checkout, "-c", "user.name=Skippy llama updater", "-c", "user.email=ci@skippy.local",
            "merge", "--no-commit", "--no-ff", head)
    except subprocess.CalledProcessError as error:
        names = git(checkout, "diff", "--name-only", "--diff-filter=U")
        if not names:
            raise
        conflicts = True
        (diagnostics / "continuation-conflicts.txt").write_text(names + "\n" + str(error) + "\n")
    # Retain the merged files (and conflict markers), while verification/repair
    # continues to compare against the protected base and freezes a direct child.
    git(checkout, "reset", "--mixed", base)
    return conflicts
