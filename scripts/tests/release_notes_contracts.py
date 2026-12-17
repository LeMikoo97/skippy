"""Offline regressions for release-notes regrouping and commit conventions."""

from __future__ import annotations

import importlib.util
import json
import os
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest
from unittest import mock

ROOT = Path(__file__).resolve().parents[2]
SCRIPTS = ROOT / "scripts"
WORKFLOW = ROOT / ".github" / "workflows" / "release.yml"
CI_WORKFLOW = ROOT / ".github" / "workflows" / "ci.yml"
PR_CHECKS_WORKFLOW = ROOT / ".github" / "workflows" / "pr-checks.yml"
GENERATE = SCRIPTS / "release-notes-generate.sh"
HOOK = ROOT / "scripts" / "hooks" / "commit-msg"


def load(name, filename):
    path = SCRIPTS / filename
    spec = importlib.util.spec_from_file_location(name, path)
    if spec is None or spec.loader is None:
        raise RuntimeError(f"unable to import {path}")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


CONVENTIONAL = load("conventional_commit", "check-conventional-commit.py")
CLASSIFY = load("release_notes_classify", "release-notes-classify.py")
REGROUP = load("release_notes_regroup", "release-notes-regroup.py")
LINK = load("release_notes_link", "release-notes-link.py")
BASE = load("release_notes_base", "release-notes-base.py")


def isolated_git_env():
    """Git config isolation for fixture repositories.

    A developer's global core.hooksPath (which may enforce this very
    convention on a deliberately invalid fixture commit) or commit.gpgsign
    must not decide whether an offline test can commit.
    """
    return {
        **os.environ,
        "GIT_CONFIG_GLOBAL": os.devnull,
        "GIT_CONFIG_SYSTEM": os.devnull,
    }


def entry(pr, subject="a change", author="someone"):
    return f"* {subject} by @{author} in https://github.com/Mesh-LLM/skippy/pull/{pr}"


BODY = "\n".join(
    [
        "## What's Changed",
        entry(1, "feat(skippy): add a thing"),
        entry(2, "fix: repair a thing"),
        entry(3, "Something without a prefix"),
        "",
        "## New Contributors",
        "* @someone made their first contribution",
        "",
        "**Full Changelog**: https://github.com/Mesh-LLM/skippy/compare/v1...v2",
        "",
    ]
)


class ConventionalCommitTest(unittest.TestCase):
    def check_message(self, subject):
        return CONVENTIONAL.check_subject(subject)

    def test_accepts_conventional_subjects(self):
        for subject in [
            "feat: add a thing",
            "feat(serving): add a thing",
            "fix!: repair a thing",
            "perf(kv-cache)!: keep recording off the inference path",
        ]:
            with self.subTest(subject=subject):
                self.assertEqual(self.check_message(subject), [], subject)

    def test_rejects_non_conventional_subjects(self):
        self.assertTrue(self.check_message("Add a thing"))
        self.assertTrue(self.check_message("feat : add a thing"))
        self.assertTrue(self.check_message("feat(scope: add a thing"))

    def test_rejects_unknown_type(self):
        problems = self.check_message("wip: add a thing")
        self.assertIn("unknown type 'wip'", " ".join(problems))

    def test_rejects_trailing_period_and_leading_capital(self):
        self.assertIn("period", " ".join(self.check_message("fix: repair a thing.")))
        self.assertIn(
            "start lowercase",
            " ".join(self.check_message("fix: Repair a thing")),
        )
        # A proper noun stands.
        self.assertEqual(self.check_message("fix: keep CUDA 13 in sync"), [])

    def test_rejects_overlong_subject(self):
        problems = self.check_message("fix: " + "x" * 120)
        self.assertIn("100", " ".join(problems))

    def test_exempts_git_and_release_authored_subjects(self):
        for subject in [
            "Merge branch 'main' into feature",
            'Revert "fix: repair a thing"',
            "fixup! fix: repair a thing",
            "squash! fix: repair a thing",
            "release: prepare v1.2.3",
            "release: prepare v1.2.3-rc.1",
        ]:
            with self.subTest(subject=subject):
                self.assertEqual(self.check_message(subject), [], subject)
        # The previous repository's version-commit shape is not exempt.
        self.assertTrue(self.check_message("v1.2.3: prepare release source"))

    def test_ignores_squash_merge_pr_suffix(self):
        self.assertEqual(self.check_message("fix: repair a thing (#388)"), [])

    def test_a_pull_request_title_is_strict(self):
        # A PR title is authored text that squash-merge copies onto main, so
        # the git-generated exemptions never apply to it.
        for subject in [
            "Merge pull request #388 from feature",
            'Revert "fix: repair a thing"',
            "fixup! fix: repair a thing",
            "release: prepare v1.2.3",
        ]:
            with self.subTest(subject=subject):
                self.assertTrue(
                    CONVENTIONAL.check_subject(subject, strict=True), subject
                )
        self.assertEqual(
            CONVENTIONAL.check_subject("fix: repair a thing", strict=True), []
        )

    def test_exemptions_still_apply_to_commit_and_range_modes(self):
        self.assertEqual(self.check_message('Revert "fix: repair a thing"'), [])
    def test_every_type_maps_to_one_placement(self):
        for kind, section in CONVENTIONAL.TYPES.items():
            # "Internal" renders as the collapsed internal block, not a
            # Keep a Changelog section.
            self.assertTrue(
                section in CLASSIFY.SECTION_ORDER or section == "Internal", kind
            )
        self.assertEqual(
            sorted(CONVENTIONAL.TYPES),
            ["build", "chore", "ci", "deps", "docs", "feat", "fix", "perf",
             "refactor", "revert", "security", "style", "test"],
        )

    def test_hook_rejects_bad_message(self):
        with tempfile.NamedTemporaryFile("w", suffix=".txt", delete=False) as handle:
            handle.write("Not conventional\n")
            path = handle.name
        result = subprocess.run(
            [sys.executable, str(SCRIPTS / "check-conventional-commit.py"), path],
            capture_output=True, text=True,
        )
        self.assertEqual(result.returncode, 1)
        self.assertIn("commit message rejected", result.stderr)

    def test_range_mode_validates_every_commit(self):
        directory = Path(tempfile.mkdtemp())
        git_env = isolated_git_env()
        subprocess.run(["git", "init", "-q"], cwd=directory, check=True, env=git_env)
        subprocess.run(["git", "config", "user.name", "t"], cwd=directory, check=True, env=git_env)
        subprocess.run(["git", "config", "user.email", "t@example.invalid"],
                       cwd=directory, check=True, env=git_env)
        tracked = directory / "tracked"
        tracked.write_text("one\n", encoding="utf-8")
        subprocess.run(["git", "add", "tracked"], cwd=directory, check=True, env=git_env)
        subprocess.run(["git", "commit", "-qm", "fix: fine"], cwd=directory, check=True, env=git_env)
        tracked.write_text("two\n", encoding="utf-8")
        subprocess.run(
            ["git", "commit", "-qam", "not conventional"],
            cwd=directory, check=True, env=git_env,
        )
        result = subprocess.run(
            [sys.executable, str(SCRIPTS / "check-conventional-commit.py"),
             "--range", "HEAD~1..HEAD"],
            capture_output=True, text=True, cwd=directory,
        )
        self.assertEqual(result.returncode, 1)
        self.assertIn("not conventional", result.stderr)


class BaseTest(unittest.TestCase):
    def test_selects_the_newest_older_stable_tag(self):
        tags = ["v0.80.9", "v0.80.10", "v0.81.0-rc.1"]
        self.assertEqual(BASE.select_release_notes_base("v0.85.0", tags), "v0.80.10")
        self.assertEqual(BASE.select_release_notes_base("v0.80.10", tags), "v0.80.9")

    def test_prerelease_targets_still_compare_to_the_last_stable(self):
        self.assertEqual(
            BASE.select_release_notes_base("v0.81.0-rc.1", ["v0.80.9"]), "v0.80.9"
        )

    def test_no_base_exists_before_the_first_stable_release(self):
        self.assertIsNone(BASE.select_release_notes_base("v0.1.0", ["v0.2.0"]))

    def test_rejects_an_invalid_target(self):
        with self.assertRaises(ValueError):
            BASE.select_release_notes_base("main", ["v1.0.0"])

    def test_numeric_versions_sort_numerically(self):
        self.assertEqual(
            BASE.select_release_notes_base("v1.0.0", ["v0.9.0", "v0.10.0"]), "v0.10.0"
        )


class ClassifyTest(unittest.TestCase):
    def plan_for(self, commits, prs=None):
        prs = prs or sorted(commits)
        built = {
            pr: {"subject": subject, "trailers": trailers}
            for pr, (subject, trailers) in commits.items()
        }
        plan, unclassified = CLASSIFY.build_plan(prs, built, "1.0.0", "2026-01-01")
        return plan, unclassified

    def sections(self, plan):
        found = {}
        for section in plan["sections"]:
            prs = list(section.get("prs", []))
            for group in section.get("groups", []):
                prs += group["prs"]
            found[section["title"]] = prs
        return found

    def test_entries_after_the_release_tail_do_not_count(self):
        body = Path(tempfile.mkdtemp()) / "body.md"
        body.write_text(
            "**Full Changelog**: compare\n" + entry(7) + "\n",
            encoding="utf-8",
        )
        self.assertFalse(CLASSIFY.body_has_entries(body))

    def test_type_drives_the_section(self):
        plan, _ = self.plan_for(
            {
                1: ("feat: add a thing", {}),
                2: ("fix: repair a thing", {}),
                3: ("perf: speed a thing up", {}),
                4: ("security: reject hostile input", {}),
            }
        )
        found = self.sections(plan)
        self.assertEqual(found["Added"], [1])
        self.assertEqual(found["Fixed"], [2])
        self.assertEqual(found["Changed"], [3])
        self.assertEqual(found["Security"], [4])

    def test_breaking_change_is_changed_not_added(self):
        plan, _ = self.plan_for({1: ("feat!: replace the subsystem", {})})
        self.assertEqual(self.sections(plan)["Changed"], [1])
        plan, _ = self.plan_for(
            {1: ("feat: replace it", {"breaking change": "the old flag is gone"})}
        )
        self.assertEqual(self.sections(plan)["Changed"], [1])

    def test_a_tooling_scope_is_internal_even_when_breaking(self):
        # A breaking marker does not make CI churn user-facing: the tooling
        # scope rule applies before the breaking fallback.
        plan, _ = self.plan_for({1: ("feat(ci)!: change the runner image", {})})
        self.assertEqual(self.sections(plan).get("Changed"), None)
        self.assertEqual(self.internal_groups(plan), {"CI and release engineering": [1]})
        plan, _ = self.plan_for(
            {1: ("fix(deps)!: bump the runtime", {"breaking change": "ABI moved"})}
        )
        self.assertEqual(self.internal_groups(plan), {"Build and dependencies": [1]})

    def internal_groups(self, plan):
        return {
            group["title"]: group["prs"] for group in plan.get("internal", {}).get("groups", [])
        }

    def test_an_explicit_trailer_still_wins_over_the_tooling_scope(self):
        plan, _ = self.plan_for(
            {1: ("fix(ci): redact runner logs", {"security": "token leak"})}
        )
        self.assertEqual(self.sections(plan)["Security"], [1])

    def test_subgroup_titles_satisfy_the_renderer_grammar(self):
        # A scope is used as a display heading, so it must match the title
        # grammar regroup validates: underscores become spaces.
        named = CLASSIFY.subgroups(
            {"kv_cache": [f"p{n}" for n in range(10)],
             "serving": [f"q{n}" for n in range(11)]}
        )
        self.assertIsNotNone(named)
        for group in named:
            self.assertRegex(group["title"], REGROUP.TITLE_RE, group["title"])
        self.assertIn("kv cache", [group["title"] for group in named])

    def test_the_record_subject_comes_from_the_pull_request_title(self):
        # build_entry renders the PR title; the classifier must read the type
        # from the same title, not from the raw commit subject. load_links
        # hands apply_links integer keys, which the merge preserves.
        records = CLASSIFY.apply_links(
            {},
            {7: {"subject": "fix: from the commit", "trailers": {},
                 "pr_title": "feat: from the pull request"}},
        )
        self.assertEqual(records[7]["subject"], "feat: from the pull request")
        section, _ = CLASSIFY.classify(records[7])
        self.assertEqual(section, "Added")
        kept = CLASSIFY.apply_links(
            {}, {8: {"subject": "fix: from the commit", "trailers": {}}}
        )
        self.assertEqual(kept[8]["subject"], "fix: from the commit")

    def test_release_notes_trailer_overrides_the_type(self):
        plan, _ = self.plan_for(
            {1: ("fix: redact provider health details", {"release-notes": "Security"})}
        )
        self.assertEqual(self.sections(plan)["Security"], [1])

    def test_tooling_scopes_are_internal_whatever_the_type(self):
        plan, _ = self.plan_for(
            {
                1: ("fix(ci): make CUDA checks hermetic", {}),
                2: ("feat(bench): run a new suite", {}),
                3: ("fix(skippy): restore prefix reuse", {}),
            }
        )
        internal = [pr for group in plan["internal"]["groups"] for pr in group["prs"]]
        self.assertEqual(sorted(internal), [1, 2])
        self.assertEqual(self.sections(plan)["Fixed"], [3])

    def test_non_conventional_entries_are_not_guessed(self):
        plan, unclassified = self.plan_for(
            {1: ("Stop persisting KV cache state to disk", {})}
        )
        self.assertEqual(unclassified, 1)
        self.assertEqual(self.sections(plan)["Other changes"], [1])

    def test_missing_commit_is_not_guessed(self):
        plan, unclassified = CLASSIFY.build_plan([7], {}, "1.0.0", "2026-01-01")
        self.assertEqual(unclassified, 1)
        self.assertEqual(self.sections(plan)["Other changes"], [7])

    def test_small_scopes_do_not_earn_subheadings(self):
        self.assertIsNone(CLASSIFY.subgroups({"serving": [1, 2], "ui": [3]}))
        groups = CLASSIFY.subgroups(
            {"serving": list(range(10)), "ui": list(range(10, 20)), "cli": [99]}
        )
        titles = [group["title"] for group in groups]
        self.assertEqual(titles, ["serving", "ui", "Other"])


class RegroupTest(unittest.TestCase):
    def setUp(self):
        self.dir = Path(tempfile.mkdtemp())
        self.body = self.dir / "body.md"
        self.body.write_text(BODY, encoding="utf-8")

    def render(self, plan):
        plan_path = self.dir / "plan.json"
        plan_path.write_text(json.dumps(plan), encoding="utf-8")
        out = self.dir / "out.md"
        result = subprocess.run(
            [
                sys.executable,
                str(SCRIPTS / "release-notes-regroup.py"),
                "--body", str(self.body),
                "--plan", str(plan_path),
                "--out", str(out),
            ],
            capture_output=True,
            text=True,
        )
        return result, out

    def test_preserves_every_pull_request_and_its_credit(self):
        plan = {
            "version": "1.0.0",
            "sections": [{"title": "Added", "prs": [1, 2, 3]}],
        }
        result, out = self.render(plan)
        self.assertEqual(result.returncode, 0, result.stderr)
        rendered = out.read_text(encoding="utf-8")
        keep = lambda text: [
            line
            for line in text.splitlines()
            if line.startswith("* ") and "/pull/" in line
        ]
        original, emitted = keep(BODY), keep(rendered)
        self.assertEqual(len(original), len(emitted))
        # The subject may lose its type prefix; the credit tail never changes.
        credits = lambda lines: sorted(line[line.index(" by @"):] for line in lines)
        self.assertEqual(credits(original), credits(emitted))

    def test_strips_the_type_prefix_and_sentence_cases_the_subject(self):
        _, out = self.render(
            {"version": "1.0.0", "sections": [{"title": "Added", "prs": [1, 2, 3]}]}
        )
        rendered = out.read_text(encoding="utf-8")
        self.assertIn("* Add a thing by @someone", rendered)
        self.assertIn("* Repair a thing by @someone", rendered)
        self.assertNotIn("feat(skippy):", rendered)
        self.assertNotIn("* fix:", rendered)

    def test_leaves_an_unprefixed_subject_exactly_as_written(self):
        _, out = self.render(
            {"version": "1.0.0", "sections": [{"title": "Added", "prs": [1, 2, 3]}]}
        )
        self.assertIn("* Something without a prefix by @someone", out.read_text(encoding="utf-8"))

    def test_preserves_the_tail(self):
        _, out = self.render(
            {"version": "1.0.0", "sections": [{"title": "Added", "prs": [1, 2, 3]}]}
        )
        rendered = out.read_text(encoding="utf-8")
        self.assertIn("## New Contributors", rendered)
        self.assertIn("**Full Changelog**", rendered)

    def test_preserves_publisher_text_above_the_entries(self):
        # The release publisher writes a build identity line and qualification
        # status before GitHub's generated notes; the regrouped body keeps it
        # verbatim instead of dropping everything that is not an entry.
        (self.dir / "prefixed.md").write_text(
            "\n".join(
                [
                    "Skippy source: 1f2cae2d2d255909d8505df246540f6f47052142",
                    "",
                    "Build and archive checks only. Inference qualification is pending.",
                    "",
                    "## What's Changed",
                    entry(1, "feat: add a thing"),
                    "",
                    "**Full Changelog**: https://github.com/o/r/compare/v1...v2",
                    "",
                ]
            )
            + "\n",
            encoding="utf-8",
        )
        plan_path = self.dir / "plan.json"
        plan_path.write_text(
            json.dumps({"version": "1.0.0", "sections": [{"title": "Added", "prs": [1]}]}),
            encoding="utf-8",
        )
        out = self.dir / "out.md"
        result = subprocess.run(
            [
                sys.executable,
                str(SCRIPTS / "release-notes-regroup.py"),
                "--body", str(self.dir / "prefixed.md"),
                "--plan", str(plan_path),
                "--out", str(out),
            ],
            capture_output=True, text=True,
        )
        self.assertEqual(result.returncode, 0, result.stderr)
        rendered = out.read_text(encoding="utf-8")
        self.assertTrue(rendered.startswith(
            "Skippy source: 1f2cae2d2d255909d8505df246540f6f47052142\n"
        ), rendered)
        self.assertIn("Build and archive checks only. Inference qualification is pending.", rendered)
        # GitHub's furniture heading is dropped: the sections replace it.
        self.assertNotIn("## What's Changed", rendered)
        self.assertIn("## [1.0.0]", rendered)

    def test_a_body_without_publisher_text_still_starts_at_the_version_heading(self):
        _, out = self.render(
            {"version": "1.0.0", "sections": [{"title": "Added", "prs": [1, 2, 3]}]}
        )
        self.assertTrue(out.read_text(encoding="utf-8").startswith("## [1.0.0]"))

    def test_publisher_text_survives_a_body_without_a_tail_marker(self):
        # The publish flow appends qualification paragraphs after the
        # generated notes; bodies without a New Contributors/Full Changelog
        # marker (a recovered cherry-pick release) have no tail at all, and
        # both the source line and the paragraphs must still survive.
        (self.dir / "bare.md").write_text(
            "\n".join(
                [
                    "Skippy source: 1f2cae2d2d255909d8505df246540f6f47052142",
                    "",
                    "Build and archive checks only. Inference qualification is pending.",
                    entry(1, "fix: repair a thing"),
                ]
            )
            + "\n",
            encoding="utf-8",
        )
        plan_path = self.dir / "plan.json"
        plan_path.write_text(
            json.dumps({"version": "1.0.0", "sections": [{"title": "Fixed", "prs": [1]}]}),
            encoding="utf-8",
        )
        out = self.dir / "out.md"
        result = subprocess.run(
            [
                sys.executable,
                str(SCRIPTS / "release-notes-regroup.py"),
                "--body", str(self.dir / "bare.md"),
                "--plan", str(plan_path),
                "--out", str(out),
            ],
            capture_output=True, text=True,
        )
        self.assertEqual(result.returncode, 0, result.stderr)
        rendered = out.read_text(encoding="utf-8")
        self.assertTrue(rendered.startswith(
            "Skippy source: 1f2cae2d2d255909d8505df246540f6f47052142\n"
        ), rendered)
        self.assertIn("Inference qualification is pending.", rendered)
        self.assertIn("## [1.0.0]", rendered)

    def test_refuses_a_plan_that_drops_an_entry(self):
        result, _ = self.render(
            {"version": "1.0.0", "sections": [{"title": "Added", "prs": [1, 2]}]}
        )
        self.assertEqual(result.returncode, 1)
        self.assertIn("missing from the plan", result.stderr)

    def test_refuses_a_plan_that_duplicates_an_entry(self):
        result, _ = self.render(
            {
                "version": "1.0.0",
                "sections": [
                    {"title": "Added", "prs": [1, 2, 3]},
                    {"title": "Fixed", "prs": [1]},
                ],
            }
        )
        self.assertEqual(result.returncode, 1)
        self.assertIn("more than one section", result.stderr)

    def test_refuses_a_plan_with_an_unknown_pr(self):
        result, _ = self.render(
            {"version": "1.0.0", "sections": [{"title": "Added", "prs": [1, 2, 3, 42]}]}
        )
        self.assertEqual(result.returncode, 1)
        self.assertIn("not in the release body", result.stderr)

    def test_internal_section_is_collapsed_with_a_count(self):
        plan = {
            "version": "1.0.0",
            "sections": [{"title": "Added", "prs": [1]}],
            "internal": {
                "summary": "internal work",
                "groups": [{"title": "CI", "prs": [2, 3]}],
            },
        }
        _, out = self.render(plan)
        rendered = out.read_text(encoding="utf-8")
        self.assertIn("<details>", rendered)
        self.assertIn("(2 changes)</summary>", rendered)
        # GitHub needs a blank line after <summary> to render the Markdown.
        self.assertIn("</summary>\n\n", rendered)


class WorkflowContractTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.workflow = WORKFLOW.read_text(encoding="utf-8")
        cls.notes_job = cls.workflow.split("  release_notes:", 1)[1].split("\n  publish_crates:", 1)[0]

    def test_runs_after_publish_and_only_for_stable_releases(self):
        self.assertIn("needs: [admission, publish]", self.notes_job)
        self.assertIn("needs.admission.outputs.prerelease != 'true'", self.notes_job)
        self.assertIn("needs.admission.outputs.release_notes_base != ''", self.notes_job)
        self.assertIn("!inputs.canary", self.notes_job)

    def test_declares_least_privilege_and_a_timeout(self):
        self.assertIn("contents: write", self.notes_job)
        self.assertIn("pull-requests: read", self.notes_job)
        self.assertLessEqual(int(self.notes_job.split("timeout-minutes: ")[1].split()[0]), 45)

    def test_checkout_is_pinned_and_credential_free(self):
        self.assertIn("actions/checkout@", self.notes_job)
        self.assertIn("persist-credentials: false", self.notes_job)
        self.assertIn("fetch-depth: 0", self.notes_job)

    def test_publishing_step_owns_the_token(self):
        self.assertIn("GH_TOKEN: ${{ github.token }}", self.notes_job)
        self.assertNotIn("secrets.", self.notes_job)

    def test_evidence_is_uploaded_with_a_pinned_action(self):
        self.assertIn("actions/upload-artifact@", self.notes_job)
        self.assertIn("release-notes-", self.notes_job)

    def test_agent_failures_never_fail_the_job(self):
        generate = GENERATE.read_text(encoding="utf-8")
        self.assertIn("keeping deterministic notes", generate)
        # The only hard failures are the entry-set gates and the approval gate.
        self.assertIn("the link pass dropped a published entry", generate)
        self.assertIn("deterministic render changed the entry set", generate)

    def test_agent_never_receives_publish_credentials(self):
        generate = GENERATE.read_text(encoding="utf-8")
        self.assertIn("env -u GH_TOKEN -u GITHUB_TOKEN", generate)

    def test_deterministic_pass_gates_before_publishing(self):
        generate = GENERATE.read_text(encoding="utf-8")
        self.assertLess(
            generate.index("verify_entries"),
            generate.index("gh release edit"),
        )

    def test_admission_publishes_the_comparison_base(self):
        self.assertIn("release_notes_base: ${{ steps.admit.outputs.release_notes_base }}", self.workflow)
        self.assertIn("release-notes-base", self.workflow)

    def test_the_draft_carries_github_generated_notes(self):
        self.assertIn("--generate-notes", self.workflow)
        self.assertIn("--notes-start-tag", self.workflow)

    def test_publishing_preserves_the_generated_body(self):
        self.assertIn("--notes-file \"$body_file\"", self.workflow)
        # The old behaviour replaced the whole body, discarding the generated
        # list; its bare --notes edit must be gone.
        self.assertNotIn('--notes "$notes"', self.workflow)


class CommitConventionEnforcementTest(unittest.TestCase):
    """The hook is opt-in per clone, so CI is what actually enforces this.

    The job lives in the protected aggregate controller, not ci.yml: that
    controller triggers unfiltered for every pull request (documentation-only
    PRs included) and re-runs on `edited`, so a title change re-judges the
    title that produced the last verdict.
    """

    @classmethod
    def setUpClass(cls):
        cls.ci = CI_WORKFLOW.read_text(encoding="utf-8")
        cls.controller = PR_CHECKS_WORKFLOW.read_text(encoding="utf-8")
        cls.job = cls.controller.split("  commit_convention:", 1)[1].split(
            "\n  aggregate:", 1
        )[0]

    def test_lives_in_the_unfiltered_controller_not_ci(self):
        self.assertIn("  commit_convention:", self.controller)
        self.assertNotIn("commit_convention", self.ci)
        trigger = self.controller.split("pull_request_target:", 1)[1].split(
            "workflow_run:", 1
        )[0]
        self.assertIn("edited", trigger)
        # No path filters: a documentation-only PR still gets the title gate.
        self.assertNotIn("paths:", trigger)

    def test_only_runs_for_pull_request_events(self):
        # workflow_run, check_run, and status events carry no pull request
        # context, so the job must skip them rather than judge an empty title.
        self.assertIn("if: github.event_name == 'pull_request_target'", self.job)

    def test_a_title_edit_rejudgets_the_title(self):
        # `edited` is in the controller's trigger types (pinned above), and
        # the job reads the live title; the concurrency group is per head sha,
        # so the newest title state wins.
        self.assertIn("PR_TITLE: ${{ github.event.pull_request.title }}", self.job)

    def test_validates_the_pr_title_because_squash_uses_it_as_the_subject(self):
        self.assertIn("PR_TITLE: ${{ github.event.pull_request.title }}", self.job)
        self.assertIn('--message "$PR_TITLE"', self.job)

    def test_untrusted_text_is_never_interpolated_into_the_shell(self):
        self.assertNotIn("${{ github.event.pull_request.title }}\" \"", self.job)
        self.assertNotIn("${{ github.event.pull_request.body }}", self.job)

    def test_validates_protected_text_only_and_checks_out_main(self):
        # The job reads PR-authored text through the environment; the checkout
        # is main (like the aggregate), so candidate code never executes here.
        self.assertIn("ref: main", self.job)

    def test_validates_the_title_strictly(self):
        # A PR title is authored text; the strict-mode pin lives in
        # ConventionalCommitTest, and the job must use --message, which is the
        # strict path.
        self.assertIn('--message "$PR_TITLE"', self.job)
        self.assertNotIn("check-conventional-commit.py \"$PR_TITLE\"", self.job)
    def test_runs_on_the_shared_depot_conditional(self):
        # ci-gate.test.cjs requires every pr-checks.yml job to route through
        # vars.SKIPPY_DEPOT_RUNNERS_ENABLED; a plain label fails the gate.
        self.assertIn(
            "runs-on: ${{ vars.SKIPPY_DEPOT_RUNNERS_ENABLED == 'true' &&"
            " 'depot-ubuntu-24.04-4' || 'ubuntu-24.04' }}",
            self.job,
        )

    def test_gate_is_not_armed_until_the_script_is_on_the_default_branch(self):
        # The checkout is the default branch, so the script is absent while
        # this convention's introduction PR is open; the job must pass with a
        # notice instead of failing on a missing file.
        self.assertIn("[[ ! -f scripts/check-conventional-commit.py ]]", self.job)
        guard = self.job.split("[[ ! -f scripts/check-conventional-commit.py ]]", 1)[1]
        self.assertIn("exit 0", guard.split("fi", 1)[0])

    def test_failure_output_points_at_the_local_hook(self):
        result = subprocess.run(
            [sys.executable, str(SCRIPTS / "check-conventional-commit.py"),
             "--message", "Not conventional"],
            capture_output=True, text=True,
        )
        self.assertEqual(result.returncode, 1)
        self.assertIn("just hooks-install", result.stderr)


class LocalHookActivationTest(unittest.TestCase):
    """Git cannot activate a committed hook on clone, so builds do it."""

    UNIX = ROOT / "scripts" / "build-development-product.sh"
    WINDOWS = ROOT / "scripts" / "build-windows.ps1"

    def test_every_platform_build_entry_point_enables_hooks(self):
        self.assertIn("core.hooksPath scripts/hooks", self.UNIX.read_text(encoding="utf-8"))
        self.assertIn("core.hooksPath scripts/hooks", self.WINDOWS.read_text(encoding="utf-8"))

    def test_activation_is_skipped_in_ci(self):
        self.assertIn('[[ -z "${CI:-}" ]]', self.UNIX.read_text(encoding="utf-8"))
        self.assertIn("if ($env:CI) { return }", self.WINDOWS.read_text(encoding="utf-8"))

    def test_activation_never_overrides_a_developer_choice(self):
        unix = self.UNIX.read_text(encoding="utf-8")
        self.assertIn("--get core.hooksPath", unix)
        self.assertIn("hooks-install", (ROOT / "ci" / "automation.just").read_text(encoding="utf-8"))

    def test_agents_are_told_to_install_the_hook(self):
        self.assertIn("hooks-install", (ROOT / "AGENTS.md").read_text(encoding="utf-8"))


class SubjectNormalizationTest(unittest.TestCase):
    def subject(self, line):
        return REGROUP.render_entry(line).split(" by @")[0][2:]

    def entry(self, subject):
        return f"* {subject} by @x in https://github.com/Mesh-LLM/skippy/pull/1"

    def test_strips_type_scope_and_breaking_marker(self):
        cases = {
            "feat(skippy): load SafeTensors checkpoints directly":
                "Load SafeTensors checkpoints directly",
            "fix: repair a thing": "Repair a thing",
            "chore(deps)!: drop the old runtime": "Drop the old runtime",
            "perf(kv-cache): keep recording off the inference path":
                "Keep recording off the inference path",
        }
        for original, expected in cases.items():
            self.assertEqual(self.subject(self.entry(original)), expected)

    def test_strips_legacy_and_uppercase_prefixes(self):
        self.assertEqual(
            self.subject(self.entry("runtime: use the workspace version as the runtime release identity")),
            "Use the workspace version as the runtime release identity",
        )
        self.assertEqual(
            self.subject(self.entry("CI: pin the release lane to merged policy")),
            "Pin the release lane to merged policy",
        )

    def test_never_strips_an_unrecognised_word_before_a_colon(self):
        # A component name before a colon is a sentence, not a type.
        for subject in [
            "KV cache prefix: agent prefixes survive eviction",
            "skippy-quantize: compose-mtp splices an MTP draft",
            "Fix split serving: stages above layer 0 fail to load",
        ]:
            self.assertEqual(self.subject(self.entry(subject)), subject)

    def test_credit_is_never_touched(self):
        line = (
            "* feat(ui): render LaTeX by @ndizazzo in "
            "https://github.com/Mesh-LLM/skippy/pull/1466"
        )
        self.assertTrue(
            REGROUP.render_entry(line).endswith(
                " by @ndizazzo in https://github.com/Mesh-LLM/skippy/pull/1466"
            )
        )

    def test_a_subject_that_is_only_a_prefix_is_left_alone(self):
        self.assertEqual(self.subject(self.entry("fix:")), "fix:")


class OverrideHardeningTest(unittest.TestCase):
    def classify(self, subject, trailers):
        return CLASSIFY.classify({"subject": subject, "trailers": trailers})

    def test_invalid_override_is_not_silently_ignored(self):
        # A typo must not fall through and land a security fix in Fixed.
        self.assertEqual(
            self.classify("fix: redact health details", {"release-notes": "Secuirty"}),
            (None, None),
        )

    def test_valid_override_still_wins(self):
        section, _ = self.classify(
            "fix: redact health details", {"release-notes": "Security"}
        )
        self.assertEqual(section, "Security")

    def test_internal_override_survives_a_non_conventional_subject(self):
        plan, _ = CLASSIFY.build_plan(
            [1],
            {1: {"subject": "Some non-conventional subject",
                 "trailers": {"release-notes": "Internal"}}},
            "1.0.0",
            "2026-01-01",
        )
        groups = [g["title"] for g in plan["internal"]["groups"]]
        self.assertEqual(groups, ["Refactors, docs, and hygiene"])


class PlanMetadataTest(unittest.TestCase):
    """Plan text can be agent-authored, so it must not reach the body unchecked."""

    def setUp(self):
        self.dir = Path(tempfile.mkdtemp())
        self.body = self.dir / "body.md"
        self.body.write_text(BODY, encoding="utf-8")

    def check(self, plan, extra=()):
        path = self.dir / "plan.json"
        path.write_text(json.dumps(plan), encoding="utf-8")
        return subprocess.run(
            [sys.executable, str(SCRIPTS / "release-notes-regroup.py"),
             "--body", str(self.body), "--plan", str(path), "--check", *extra],
            capture_output=True, text=True,
        )

    def all_prs(self, **plan):
        plan.setdefault("sections", [{"title": "Added", "prs": [1, 2, 3]}])
        return plan

    def test_rejects_an_unknown_section(self):
        result = self.check(self.all_prs(sections=[{"title": "Sponsors", "prs": [1, 2, 3]}]))
        self.assertEqual(result.returncode, 1)
        self.assertIn("unknown section", result.stderr)

    def test_rejects_markup_in_a_group_title(self):
        result = self.check(self.all_prs(sections=[{
            "title": "Added",
            "groups": [{"title": "See [click](http://evil.example)", "prs": [1, 2, 3]}],
        }]))
        self.assertEqual(result.returncode, 1)
        self.assertIn("not a plain heading", result.stderr)

    def test_rejects_a_multiline_version(self):
        result = self.check(self.all_prs(version="1.0\n## Injected"))
        self.assertEqual(result.returncode, 1)
        self.assertIn("not a plain version string", result.stderr)

    def test_rejects_markup_in_the_internal_summary(self):
        result = self.check(self.all_prs(
            sections=[{"title": "Added", "prs": [1, 2]}],
            internal={"summary": "<img src=x onerror=1>",
                      "groups": [{"title": "CI", "prs": [3]}]},
        ))
        self.assertEqual(result.returncode, 1)
        self.assertIn("not a plain heading", result.stderr)

    def test_accepts_an_ordinary_plan(self):
        result = self.check(self.all_prs(version="0.81.0", date="2026-12-11"))
        self.assertEqual(result.returncode, 0, result.stderr)

    def test_metadata_from_overrides_plan_authored_version(self):
        trusted = self.dir / "trusted.json"
        trusted.write_text(json.dumps({"version": "0.81.0", "date": "2026-12-11"}))
        result = self.check(
            self.all_prs(version="9.9.9", date="1999-01-01"),
            extra=["--metadata-from", str(trusted)],
        )
        self.assertEqual(result.returncode, 0, result.stderr)


class PublishGuardTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.script = GENERATE.read_text(encoding="utf-8")

    def test_publishing_always_requires_explicit_approval(self):
        self.assertIn('"${RELEASE_NOTES_APPROVED:-}" != "true"', self.script)
        self.assertLess(
            self.script.index("RELEASE_NOTES_APPROVED"),
            self.script.index("gh release edit"),
        )

    def test_no_implicit_ci_bypass(self):
        # Any Actions context used to count as approval; a dispatch could then
        # edit a published release without an explicit signal.
        self.assertNotIn("GITHUB_ACTIONS", self.script)

    def test_the_release_job_declares_its_own_approval(self):
        workflow = WORKFLOW.read_text(encoding="utf-8")
        self.assertIn('RELEASE_NOTES_APPROVED: "true"', workflow)

    def test_agent_plan_renders_with_deterministic_metadata(self):
        self.assertIn("--metadata-from", self.script)


class EntryParsingEdgeCaseTest(unittest.TestCase):
    def test_list_splits_on_the_last_credit_delimiter(self):
        # A PR title may legitimately contain " by @".
        entry_line = (
            "* Document search by @mention support by @ndizazzo in "
            "https://github.com/Mesh-LLM/skippy/pull/1"
        )
        directory = Path(tempfile.mkdtemp())
        body = directory / "body.md"
        body.write_text("## What's Changed\n" + entry_line + "\n", encoding="utf-8")
        result = subprocess.run(
            [sys.executable, str(SCRIPTS / "release-notes-regroup.py"),
             "--body", str(body), "--list"],
            capture_output=True, text=True,
        )
        self.assertEqual(result.returncode, 0, result.stderr)
        self.assertIn("Document search by @mention support", result.stdout)

    def test_render_keeps_a_title_containing_the_delimiter_intact(self):
        entry_line = (
            "* Document search by @mention support by @ndizazzo in "
            "https://github.com/Mesh-LLM/skippy/pull/1"
        )
        self.assertEqual(REGROUP.render_entry(entry_line), entry_line)


class CalendarDateTest(unittest.TestCase):
    def setUp(self):
        self.dir = Path(tempfile.mkdtemp())
        self.body = self.dir / "body.md"
        self.body.write_text(BODY, encoding="utf-8")

    def check(self, value):
        plan = self.dir / "plan.json"
        plan.write_text(
            json.dumps({"date": value, "sections": [{"title": "Added", "prs": [1, 2, 3]}]}),
            encoding="utf-8",
        )
        return subprocess.run(
            [sys.executable, str(SCRIPTS / "release-notes-regroup.py"),
             "--body", str(self.body), "--plan", str(plan), "--check"],
            capture_output=True, text=True,
        )

    def test_rejects_a_date_that_cannot_exist(self):
        for value in ("2026-99-99", "2026-02-30", "2026-13-01"):
            with self.subTest(date=value):
                result = self.check(value)
                self.assertEqual(result.returncode, 1)
                self.assertIn("not a real YYYY-MM-DD date", result.stderr)

    def test_accepts_a_real_date(self):
        self.assertEqual(self.check("2026-12-11").returncode, 0)


class FakeGh:
    """Stands in for the `gh` CLI; records what the link pass asked for."""

    def __init__(self, pulls=None, details=None, budget=99):
        self.pulls = pulls or {}
        self.details = details or {}
        self.calls = []
        self.remaining = budget
        self.exhausted = False
        self.failures = 0

    def json(self, args):
        self.calls.append(args)
        if self.remaining <= 0:
            self.exhausted = True
            return None
        self.remaining -= 1
        if args[0] == "api":
            sha = args[1].split("/")[-2]
            return self.pulls.get(sha)
        return self.details.get(int(args[2]))


def commit(sha, subject, trailers=None):
    return {"sha": sha, "subject": subject, "trailers": trailers or {}}


class LinkTest(unittest.TestCase):
    """The link pass recovers entries GitHub credited only to a roll-up."""

    def setUp(self):
        self.dir = Path(tempfile.mkdtemp())

    def body_file(self, *entries):
        path = self.dir / "body.md"
        path.write_text(
            "\n".join(
                ["## What's Changed", *entries, "", "**Full Changelog**: compare", ""]
            ),
            encoding="utf-8",
        )
        return path

    def test_the_suffix_is_authoritative_and_costs_nothing(self):
        commits = [commit("aaa", "fix: repair a thing (#7)")]
        gh = FakeGh()
        self.assertEqual(LINK.resolve_pull_requests(commits, "o/r", gh), 0)
        self.assertEqual(commits[0]["pr"], 7)
        self.assertEqual(gh.calls, [])

    def test_a_suffixless_commit_is_linked_through_the_api(self):
        commits = [commit("aaa", "test(ci): guard selector drift")]
        gh = FakeGh(pulls={"aaa": [1733, "test(ci): guard selector drift"]})
        self.assertEqual(LINK.resolve_pull_requests(commits, "o/r", gh), 1)
        self.assertEqual(commits[0]["pr"], 1733)
        self.assertEqual(commits[0]["pr_title"], "test(ci): guard selector drift")
        self.assertTrue(commits[0]["linked_by_api"])

    def test_a_commit_the_api_cannot_place_is_not_guessed(self):
        commits = [commit("aaa", "a direct push")]
        LINK.resolve_pull_requests(commits, "o/r", FakeGh(pulls={}))
        self.assertIsNone(commits[0]["pr"])

    def test_orphans_are_credited_beneath_the_roll_up_that_carried_them(self):
        commits = [
            commit("a", "fix(serving): reject malformed tool definitions (#1761)"),
            commit("b", "fix(serving): link Apple OpenMP runtime (#1766)"),
            commit("c", "fix: address review feedback (#1789)"),
        ]
        LINK.resolve_pull_requests(commits, "o/r", FakeGh())
        gh = FakeGh(
            details={
                1761: {"title": "fix(serving): reject malformed tool definitions",
                       "author": {"login": "i386"}},
                1766: {"title": "fix(serving): link Apple OpenMP runtime",
                       "author": {"login": "i386"}},
            }
        )
        insertions, trailing = LINK.recover_entries(commits, [1789], "o/r", gh)
        self.assertEqual(trailing, [])
        self.assertEqual(list(insertions), [1789])
        self.assertEqual(
            insertions[1789],
            [
                "* fix(serving): reject malformed tool definitions by @i386 in "
                "https://github.com/o/r/pull/1761",
                "* fix(serving): link Apple OpenMP runtime by @i386 in "
                "https://github.com/o/r/pull/1766",
            ],
        )

    def test_an_orphan_with_no_carrier_after_it_is_still_credited(self):
        commits = [
            commit("a", "fix: repair a thing (#10)"),
            commit("b", "fix: repair another (#11)"),
        ]
        LINK.resolve_pull_requests(commits, "o/r", FakeGh())
        gh = FakeGh(details={11: {"title": "fix: repair another",
                                  "author": {"login": "someone"}}})
        insertions, trailing = LINK.recover_entries(commits, [10], "o/r", gh)
        self.assertEqual(insertions, {})
        self.assertEqual(len(trailing), 1)

    def test_a_body_with_no_entries_at_all_still_recovers_the_release(self):
        # GitHub credits a pull request through its merge commit, so a release
        # assembled by cherry-pick is published with nothing but the changelog
        # link.
        path = self.dir / "body.md"
        path.write_text("**Full Changelog**: compare\n", encoding="utf-8")
        lines, credited, insert_at = LINK.read_body(path)
        self.assertEqual(credited, [])

        commits = [commit("a", "fix: install composed bundles (#1844)")]
        LINK.resolve_pull_requests(commits, "o/r", FakeGh())
        gh = FakeGh(details={1844: {"title": "fix: install composed bundles",
                                    "author": {"login": "someone"}}})
        insertions, trailing = LINK.recover_entries(commits, credited, "o/r", gh)
        self.assertEqual(insertions, {})
        self.assertEqual(
            LINK.augment(lines, insert_at, insertions, trailing).splitlines(),
            [
                "* fix: install composed bundles by @someone"
                " in https://github.com/o/r/pull/1844",
                "**Full Changelog**: compare",
            ],
        )

    def test_a_pull_request_without_an_author_is_left_uncredited(self):
        commits = [commit("a", "fix: repair a thing (#10)")]
        LINK.resolve_pull_requests(commits, "o/r", FakeGh())
        insertions, trailing = LINK.recover_entries(commits, [], "o/r", FakeGh())
        self.assertEqual((insertions, trailing), ({}, []))

    def test_a_released_pull_request_is_never_credited_twice(self):
        commits = [
            commit("a", "fix: first commit (#10)"),
            commit("b", "fix: second commit (#10)"),
        ]
        LINK.resolve_pull_requests(commits, "o/r", FakeGh())
        gh = FakeGh(details={10: {"title": "fix: a thing",
                                  "author": {"login": "someone"}}})
        _, trailing = LINK.recover_entries(commits, [], "o/r", gh)
        self.assertEqual(len(trailing), 1)

    def test_augment_splices_beneath_the_carrier_and_keeps_the_tail(self):
        published = entry(1789, "fix(release): roll up the branch")
        path = self.body_file(entry(1673, "feat: a thing"), published)
        lines, credited, insert_at = LINK.read_body(path)
        self.assertEqual(credited, [1673, 1789])
        rendered = LINK.augment(lines, insert_at, {1789: ["* recovered"]}, [])
        self.assertEqual(
            rendered.splitlines(),
            [
                "## What's Changed",
                entry(1673, "feat: a thing"),
                published,
                "* recovered",
                "",
                "**Full Changelog**: compare",
            ],
        )

    def test_augment_never_drops_a_published_entry(self):
        path = self.body_file(entry(1), entry(2))
        lines, credited, insert_at = LINK.read_body(path)
        rendered = LINK.augment(lines, insert_at, {}, ["* trailing"])
        for pr in credited:
            self.assertIn(f"/pull/{pr}", rendered)
        self.assertIn("* trailing", rendered)
        self.assertLess(rendered.index("* trailing"), rendered.index("Full Changelog"))

    def test_only_api_linked_records_reach_the_classifier(self):
        commits = [
            commit("a", "fix: repair a thing (#10)"),
            commit("b", "test(ci): guard drift", {"release-notes": "Internal"}),
        ]
        LINK.resolve_pull_requests(commits, "o/r", FakeGh(pulls={"b": [1733, "test(ci): guard drift"]}))
        links = LINK.commit_links(commits)
        self.assertEqual(list(links), ["1733"])
        self.assertEqual(links["1733"]["trailers"], {"release-notes": "Internal"})

    def test_a_duplicate_record_keeps_the_first_subject_and_adds_its_trailers(self):
        commits = [
            commit("a", "fix(serving): repair a thing", {"release-notes": "Fixed"}),
            commit("b", "fix(serving): repair it again", {"security": "CVE-1"}),
        ]
        LINK.resolve_pull_requests(
            commits, "o/r", FakeGh(pulls={"a": [1733, "fix(serving): repair a thing"], "b": [1733, "fix(serving): repair it again"]})
        )
        links = LINK.commit_links(commits)
        self.assertEqual(list(links), ["1733"])
        self.assertEqual(links["1733"]["subject"], "fix(serving): repair a thing")
        self.assertEqual(
            links["1733"]["trailers"],
            {"release-notes": "Fixed", "security": "CVE-1"},
        )

    def test_a_decisive_trailer_on_a_later_duplicate_reaches_the_classifier(self):
        commits = [
            commit("a", "fix(serving): repair a thing"),
            commit("b", "fix(serving): repair it again", {"security": "CVE-1"}),
        ]
        LINK.resolve_pull_requests(
            commits, "o/r", FakeGh(pulls={"a": [1733, "fix(serving): repair a thing"], "b": [1733, "fix(serving): repair it again"]})
        )
        records = {int(pr): record for pr, record in LINK.commit_links(commits).items()}
        plan, unclassified = CLASSIFY.build_plan([1733], records, "1.0.0", "2026-01-01")
        self.assertEqual(unclassified, 0)
        self.assertEqual(
            [section for section in plan["sections"] if section["title"] == "Security"],
            [{"title": "Security", "prs": [1733]}],
        )

    def test_the_classifier_uses_a_linked_record(self):
        path = self.dir / "links.json"
        path.write_text(
            json.dumps({"1733": {"subject": "test(ci): guard drift", "trailers": {}}}),
            encoding="utf-8",
        )
        commits = CLASSIFY.load_links(path)
        plan, unclassified = CLASSIFY.build_plan([1733], commits, "1.0.0", "2026-01-01")
        self.assertEqual(unclassified, 0)
        internal = [pr for group in plan["internal"]["groups"] for pr in group["prs"]]
        self.assertEqual(internal, [1733])

    def test_classifier_preserves_suffix_metadata_when_links_overlap(self):
        body = self.body_file(entry(10), entry(11))
        links = self.dir / "links.json"
        links.write_text(json.dumps({
            "10": {"subject": "feat: API-linked subject", "trailers": {}},
            "11": {"subject": "fix: linked only", "trailers": {}},
        }), encoding="utf-8")
        output = self.dir / "plan.json"
        args = ["classify", "--body", str(body), "--range", "base..HEAD",
                "--version", "1.0.0", "--date", "2026-01-01",
                "--links", str(links), "--out", str(output)]
        for trailers, expected in [({}, "Fixed"),
                                   ({"release-notes": "Security"}, "Security")]:
            with self.subTest(trailers=trailers):
                commits = {10: {"subject": "fix: suffix record (#10)",
                                "trailers": trailers}}
                with mock.patch.object(sys, "argv", args), mock.patch.object(
                    CLASSIFY, "read_commits", return_value=commits
                ):
                    self.assertEqual(CLASSIFY.main(), 0)
                plan = json.loads(output.read_text(encoding="utf-8"))
                sections = {section["title"]: section["prs"]
                            for section in plan["sections"]}
                self.assertIn(10, sections[expected])
                self.assertIn(11, sections["Fixed"])
                self.assertNotIn("Added", sections)

    def test_timeout_stops_resolution_and_recovery_api_calls(self):
        commits = [commit("a", "fix: suffixless"),
                   commit("b", "fix: another suffixless"),
                   commit("c", "fix: known PR (#10)")]
        gh = LINK.Gh()
        with mock.patch.object(
            LINK.subprocess, "run",
            side_effect=subprocess.TimeoutExpired(["gh", "api"], 30),
        ) as run:
            self.assertEqual(LINK.resolve_pull_requests(commits, "o/r", gh), 0)
            self.assertEqual(LINK.recover_entries(commits, [], "o/r", gh), ({}, []))
            run.assert_called_once()
        self.assertEqual(commits[2]["pr"], 10)
        self.assertEqual(gh.failures, 1)
        self.assertTrue(gh.exhausted)
        body = self.body_file(entry(99))
        lines, _, insert_at = LINK.read_body(body)
        self.assertEqual(LINK.augment(lines, insert_at, {}, []), body.read_text())

    def test_the_api_budget_bounds_a_large_release(self):
        commits = [commit(str(n), f"chore: a change {n}") for n in range(5)]
        gh = FakeGh(pulls={str(n): [n, f"chore: a change {n}"] for n in range(5)}, budget=2)
        self.assertEqual(LINK.resolve_pull_requests(commits, "o/r", gh), 2)
        self.assertTrue(gh.exhausted)


class LinkPassContractTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.script = GENERATE.read_text(encoding="utf-8")

    def test_the_link_pass_runs_before_classification(self):
        self.assertLess(
            self.script.index("release-notes-link.py"),
            self.script.index("release-notes-classify.py"),
        )

    def test_a_dropped_entry_refuses_to_publish(self):
        self.assertIn("the link pass dropped a published entry", self.script)
        self.assertLess(
            self.script.index("the link pass dropped a published entry"),
            self.script.index("gh release edit"),
        )

    def test_the_published_body_is_kept_for_restore(self):
        self.assertIn("body.github.md", self.script)
        self.assertIn("--notes-file $WORKDIR/body.github.md", self.script)

    def test_giving_up_is_decided_after_the_link_pass(self):
        # A release assembled by cherry-pick is published with no entries at
        # all, which is exactly what the link pass repairs. Deciding there is
        # nothing to regroup from GitHub's body skipped that repair.
        self.assertLess(
            self.script.index("release-notes-link.py"),
            self.script.index("nothing to regroup"),
        )
        lines = self.script.splitlines()
        guard = next(i for i, line in enumerate(lines) if "nothing to regroup" in line)
        self.assertIn('--body "$WORKDIR/body.md" --has-entries', lines[guard - 1])


class ReleaseNotesGenerateIntegrationTest(unittest.TestCase):
    def test_link_only_body_is_recovered_classified_and_published(self):
        directory = Path(tempfile.mkdtemp())
        scripts = directory / "scripts"
        scripts.mkdir()
        for name in (
            "check-conventional-commit.py",
            "release-notes-classify.py",
            "release-notes-generate.sh",
            "release-notes-link.py",
            "release-notes-regroup.py",
        ):
            (scripts / name).write_bytes((SCRIPTS / name).read_bytes())
        (scripts / "release-notes-generate.sh").chmod(0o755)

        subprocess.run(["git", "init", "-q"], cwd=directory, check=True, env=isolated_git_env())
        subprocess.run(
            ["git", "config", "user.name", "Release test"], cwd=directory, check=True,
            env=isolated_git_env(),
        )
        subprocess.run(
            ["git", "config", "user.email", "release-test@example.invalid"],
            cwd=directory, check=True, env=isolated_git_env(),
        )
        tracked = directory / "tracked"
        tracked.write_text("base\n", encoding="utf-8")
        subprocess.run(
            ["git", "add", "tracked"], cwd=directory, check=True, env=isolated_git_env()
        )
        subprocess.run(
            ["git", "commit", "-qm", "chore: base"], cwd=directory, check=True,
            env=isolated_git_env(),
        )
        # These local fixture tags are lightweight even when the developer's
        # global Git config defaults to signing tags and opening an editor.
        subprocess.run(
            ["git", "tag", "--no-sign", "v1"], cwd=directory, check=True,
            env=isolated_git_env(),
        )
        tracked.write_text("fixed\n", encoding="utf-8")
        subprocess.run(
            ["git", "commit", "-qam", "fix: recover the release entry"],
            cwd=directory, check=True, env=isolated_git_env(),
        )
        subprocess.run(
            ["git", "tag", "--no-sign", "v2"], cwd=directory, check=True,
            env=isolated_git_env(),
        )

        fake_bin = directory / "bin"
        fake_bin.mkdir()
        published = directory / "published.md"
        fake_gh = fake_bin / "gh"
        fake_gh.write_text(
            """#!/usr/bin/env python3
import json, os, pathlib, shutil, sys
args = sys.argv[1:]
published = pathlib.Path(os.environ["FAKE_GH_PUBLISHED"])
if args[:2] == ["release", "view"]:
    if published.exists():
        sys.stdout.write(published.read_text())
    else:
        print("**Full Changelog**: compare")
elif args[:1] == ["api"]:
    print(json.dumps([1844, "fix: recover the release entry"]))
elif args[:2] == ["pr", "view"]:
    print(json.dumps({"title": "fix: recover the release entry", "author": {"login": "someone"}}))
elif args[:2] == ["release", "edit"]:
    source = pathlib.Path(args[args.index("--notes-file") + 1])
    shutil.copyfile(source, published)
else:
    raise SystemExit(f"unexpected gh invocation: {args}")
""",
            encoding="utf-8",
        )
        fake_gh.chmod(0o755)

        work = directory / "work"
        env = {
            **isolated_git_env(),
            "PATH": str(fake_bin) + os.pathsep + os.environ["PATH"],
            "FAKE_GH_PUBLISHED": str(published),
            "GITHUB_REPOSITORY": "o/r",
            "RELEASE_TAG": "v2",
            "RELEASE_NOTES_BASE": "v1",
            "RELEASE_NOTES_APPROVED": "true",
            "RELEASE_NOTES_WORKDIR": str(work),
            # Pin the run's mode: an inherited DRY_RUN would skip publication
            # and an inherited AGENT_MODEL could reach a real, installed agent.
            "DRY_RUN": "false",
            "AGENT_MODEL": "",
        }
        result = subprocess.run(
            [str(scripts / "release-notes-generate.sh")],
            cwd=directory,
            env=env,
            capture_output=True,
            text=True,
        )
        self.assertEqual(result.returncode, 0, result.stderr)
        rendered = published.read_text(encoding="utf-8")
        self.assertIn("### Fixed", rendered)
        self.assertIn("https://github.com/o/r/pull/1844", rendered)


if __name__ == "__main__":
    unittest.main()
