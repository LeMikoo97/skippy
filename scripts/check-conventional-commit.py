#!/usr/bin/env python3
"""Validate a commit message against Conventional Commits v1.0.0.

Release notes are regrouped deterministically from the canonical squash-merge
commit subjects (see .agents/skills/release-notes/SKILL.md), so the type/scope
prefix on a subject is release metadata, not decoration.

Usage:
    check-conventional-commit.py <commit-message-file>
    check-conventional-commit.py --message "fix(serving): restore prefix reuse"
    check-conventional-commit.py --range origin/main..HEAD

`--message` validates a pull request title strictly: a title is authored text
that squash-merge copies onto main, so the git-generated exemptions
(Merge/Revert/fixup!/release: prepare) never apply to it.
"""

from __future__ import annotations

import argparse
import re
import subprocess
import sys

# Closed set: every type maps to exactly one Keep a Changelog section.
TYPES = {
    "feat": "Added",
    "fix": "Fixed",
    "perf": "Changed",
    "security": "Security",
    "revert": "Changed",
    "refactor": "Internal",
    "style": "Internal",
    "test": "Internal",
    "build": "Internal",
    "deps": "Internal",
    "ci": "Internal",
    "chore": "Internal",
    "docs": "Internal",
}

SUBJECT_RE = re.compile(
    r"^(?P<type>[a-z]+)"
    r"(?:\((?P<scope>[a-z0-9][a-z0-9._/-]*)\))?"
    r"(?P<breaking>!)?"
    r": (?P<description>.+)$"
)

# Git and the release workflow author these; they are never release entries.
# `release: prepare vX.Y.Z` is the version-only commit a release run stages on
# top of main, and the tag points at it.
EXEMPT_RE = re.compile(
    r"^(Merge |Revert \"|fixup! |squash! |amend! )"
    r"|^release: prepare v?\d+\.\d+\.\d+[^:]*$"
)

MAX_SUBJECT = 100
TRAILING_PR_RE = re.compile(r"\s*\(#\d+\)$")


def check_subject(subject, strict=False):
    """Return a list of problems with one commit subject.

    strict=True is for pull request titles: they are never git-generated
    commits, so the Merge/Revert/fixup/release exemptions do not apply.
    """
    if not subject.strip():
        return ["empty commit subject"]
    if not strict and EXEMPT_RE.search(subject):
        return []

    # GitHub appends "(#1234)" when squash-merging; judge the authored part.
    authored = TRAILING_PR_RE.sub("", subject)
    match = SUBJECT_RE.match(authored)
    if not match:
        return [
            "subject is not Conventional Commits v1.0.0",
            "  expected: <type>(<optional scope>)<optional !>: <description>",
            f"  received: {subject}",
            f"  types:    {', '.join(sorted(TYPES))}",
        ]

    problems = []
    kind = match.group("type")
    if kind not in TYPES:
        problems.append(
            f"unknown type '{kind}'; use one of: {', '.join(sorted(TYPES))}"
        )
    description = match.group("description")
    if description.endswith("."):
        problems.append("description must not end with a period")
    if description[0].isupper() and not description.split()[0].isupper():
        problems.append("description should start lowercase unless it is a proper noun")
    if len(authored) > MAX_SUBJECT:
        problems.append(
            f"subject is {len(authored)} characters; keep it under {MAX_SUBJECT}"
        )
    return problems


def report(subject, problems, stream=sys.stderr):
    print(f"commit message rejected: {subject}", file=stream)
    for problem in problems:
        print(f"  {problem}", file=stream)
    print(
        "\nConventional Commits: https://www.conventionalcommits.org/en/v1.0.0/\n"
        "The type decides which release-notes section the change lands in.\n"
        "Add a 'Release-Notes: <Section>' trailer to override, or\n"
        "'BREAKING CHANGE: <what>' for a breaking change.\n"
        "\nCatch this at commit time instead of in CI:  just hooks-install\n"
        "The repository squash-merges, so the pull request title becomes the\n"
        "commit subject on main.\n"
        "Bypass once with --no-verify if you know the commit is not a release entry.",
        file=stream,
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    source = parser.add_mutually_exclusive_group(required=True)
    source.add_argument("file", nargs="?", help="path to a commit message file")
    source.add_argument("--message", help="validate this subject directly")
    source.add_argument("--range", help="validate every commit in a git range")
    args = parser.parse_args()

    if args.range:
        out = subprocess.run(
            ["git", "log", "--format=%B%x1e", "--no-merges", args.range],
            capture_output=True,
            text=True,
            check=True,
        ).stdout
        failed = False
        for record in out.split("\x1e"):
            lines = [line for line in record.strip("\n").splitlines() if line.strip()]
            if not lines:
                continue
            problems = check_subject(lines[0])
            if problems:
                report(lines[0], problems)
                failed = True
        return 1 if failed else 0

    subject = ""
    if args.message is not None:
        # A pull request title is authored text that squash-merge copies onto
        # main; git-generated exemptions never apply to it.
        subject = args.message.splitlines()[0] if args.message.strip() else ""
        problems = check_subject(subject, strict=True)
        if problems:
            report(subject, problems)
            return 1
        return 0

    with open(args.file, encoding="utf-8") as handle:
        lines = [
            line
            for line in handle.read().splitlines()
            if not line.startswith("#")
        ]
    subject = lines[0] if lines else ""

    problems = check_subject(subject)
    if problems:
        report(subject, problems)
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
