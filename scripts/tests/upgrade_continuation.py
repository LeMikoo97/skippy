"""Offline continuing-upgrade rehearsals with real divergent Git histories."""

import importlib.util
import io
import json
import os
import subprocess
import tempfile
import unittest
from contextlib import ExitStack
from pathlib import Path
from unittest.mock import patch

from lib.upgrade_continuation import continuation, seed
from lib.upgrade_source import PIN, git, restore_at

ROOT = Path(__file__).resolve().parents[2]
OLD, LATEST = "b" * 40, "c" * 40


def module(name):
    spec = importlib.util.spec_from_file_location(name.replace("-", "_"), ROOT / "scripts" / (name + ".py"))
    result = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(result)
    return result


def commit(root, message):
    git(root, "add", "-A")
    git(root, "-c", "user.name=Fixture", "-c", "user.email=fixture@skippy.local",
        "-c", "commit.gpgsign=false", "commit", "-m", message)
    return git(root, "rev-parse", "HEAD")


def fixture(directory, *, conflict=False, disallowed=False):
    root = directory / "repo"
    root.mkdir()
    git(root, "init", "--initial-branch=main")
    (root / PIN).parent.mkdir()
    (root / PIN).write_text("a" * 40 + "\n")
    (root / ".gitignore").write_text("/target/\n/.deps/\n")
    patches = root / "llama_cpp/patches"
    patches.mkdir()
    (patches / "fixture.patch").write_text("original\n")
    base = commit(root, "protected base")
    git(root, "checkout", "-b", "automation/llama-" + base[:12])
    (root / PIN).write_text(OLD + "\n")
    (patches / "fixture.patch").write_text("previous repair\n")
    if disallowed:
        (root / "workflow.yml").write_text("unadmitted code\n")
    head = commit(root, "yesterday's upgrade and repair")
    previous = {"number": 123, "branch": "automation/llama-" + base[:12], "head": head,
                "url": "https://github.com/Mesh-LLM/skippy/pull/123", "upstream_sha": OLD}
    git(root, "checkout", "main")
    (patches / ("fixture.patch" if conflict else "main.patch")).write_text("new main fix\n")
    current = commit(root, "main advanced overnight")
    return root, current, previous


class ContinuingSource(unittest.TestCase):
    def test_three_way_carry_preserves_repairs_and_new_main_and_old_commits(self):
        with tempfile.TemporaryDirectory() as tmp:
            directory = Path(tmp)
            root, base, previous = fixture(directory)
            checkout = directory / "candidate"
            git(directory, "clone", str(root), str(checkout))
            diagnostics = directory / "diagnostics"
            self.assertFalse(seed(checkout, previous, diagnostics))
            self.assertEqual(git(checkout, "rev-parse", "HEAD"), base)
            self.assertEqual((checkout / "llama_cpp/patches/fixture.patch").read_text(), "previous repair\n")
            self.assertEqual((checkout / "llama_cpp/patches/main.patch").read_text(), "new main fix\n")
            recovered = directory / "recovered"
            git(directory, "clone", "--branch", "upgrade-previous",
                str(diagnostics / "recovery/previous-pr.bundle"), str(recovered))
            self.assertEqual(git(recovered, "rev-parse", "HEAD"), previous["head"])

    def test_conflicts_are_recorded_and_left_for_bounded_repair_on_current_base(self):
        with tempfile.TemporaryDirectory() as tmp:
            directory = Path(tmp)
            root, base, previous = fixture(directory, conflict=True)
            checkout = directory / "candidate"
            git(directory, "clone", str(root), str(checkout))
            diagnostics = directory / "diagnostics"
            self.assertTrue(seed(checkout, previous, diagnostics))
            self.assertEqual(git(checkout, "rev-parse", "HEAD"), base)
            text = (checkout / "llama_cpp/patches/fixture.patch").read_text()
            self.assertIn("previous repair", text)
            self.assertIn("new main fix", text)
            self.assertIn("<<<<<<<", text)
            self.assertIn("fixture.patch", (diagnostics / "continuation-conflicts.txt").read_text())
            self.assertFalse((checkout / ".git/MERGE_HEAD").exists())

    def test_unadmitted_changes_and_changed_pin_fail_before_merge(self):
        for disallowed in (False, True):
            with self.subTest(disallowed=disallowed), tempfile.TemporaryDirectory() as tmp:
                directory = Path(tmp)
                root, base, previous = fixture(directory, disallowed=disallowed)
                if not disallowed:
                    previous["upstream_sha"] = LATEST
                checkout = directory / "candidate"
                git(directory, "clone", str(root), str(checkout))
                with self.assertRaisesRegex(ValueError, "allowlist|pin differs"):
                    seed(checkout, previous, directory / "diagnostics")
                self.assertEqual(git(checkout, "rev-parse", "HEAD"), base)
                self.assertFalse(git(checkout, "status", "--porcelain"))

    def test_next_release_freezes_carried_repairs_as_a_direct_child_and_restorable_bundle(self):
        self.freeze(False)

    def test_conflicting_previous_pr_reaches_repair_before_verification_and_freezes_resolved_work(self):
        self.freeze(True)

    def freeze(self, conflict):
        source = module("upgrade-source")
        with tempfile.TemporaryDirectory() as tmp:
            root, base, previous = fixture(Path(tmp), conflict=conflict)
            events = []
            real_command = source.command
            def native(argv, **kwargs):
                return None if argv[0] == "just" else real_command(argv, **kwargs)
            def repair(checkout, diagnostics, **kwargs):
                events.append("repair")
                self.assertEqual((checkout / PIN).read_text().strip(), LATEST)
                self.assertTrue((diagnostics / "continuation-conflicts.txt").is_file())
                (checkout / "llama_cpp/patches/fixture.patch").write_text("previous repair\nnew main fix\n")
            def verify(checkout):
                events.append("verify")
                self.assertEqual((checkout / PIN).read_text().strip(), LATEST)
                text = (checkout / "llama_cpp/patches/fixture.patch").read_text()
                self.assertIn("previous repair", text)
                self.assertNotIn("<<<<<<<", text)
                if conflict:
                    self.assertIn("new main fix", text)
                else:
                    self.assertEqual((checkout / "llama_cpp/patches/main.patch").read_text(), "new main fix\n")
            cwd = Path.cwd()
            try:
                os.chdir(root)
                with ExitStack() as stack:
                    for name in ("seed_patch_preimages", "check_upgrade_coverage", "write_native_recipe"):
                        stack.enter_context(patch.object(source, name))
                    stack.enter_context(patch.object(source, "regenerate", side_effect=verify))
                    verified = stack.enter_context(patch.object(source, "verify_offline", side_effect=verify))
                    stack.enter_context(patch.object(source, "command", side_effect=native))
                    repaired = stack.enter_context(patch.object(source, "repair", side_effect=repair))
                    stack.enter_context(patch.dict(os.environ, SKIPPY_UPGRADE_REPAIR_COMMAND='["agent"]'))
                    stack.enter_context(patch("sys.stdout", io.StringIO()))
                    source.prepare(LATEST, previous=continuation(json.dumps(previous)))
                    verified.assert_called_once()
                    self.assertEqual(events[0], "repair" if conflict else "verify")
                    self.assertEqual(repaired.call_count, int(conflict))
                output = root / "target/llama-upgrade"
                metadata = json.loads((output / "candidate.json").read_text())
                candidate = metadata["candidate_sha"]
                restore_at(root, output / "candidate.bundle", candidate)
                self.assertEqual(git(root, "rev-list", "--parents", "-n1", candidate), f"{candidate} {base}")
                verify(root)
                self.assertTrue((output / "diagnostics/recovery/previous-pr.bundle").is_file())
            finally:
                os.chdir(cwd)


class Publication(unittest.TestCase):
    def setUp(self):
        self.publisher = module("upgrade-publish")
        self.previous = {"number": 123, "branch": "automation/llama-" + "a" * 12, "head": "d" * 40,
                         "url": "https://github.com/Mesh-LLM/skippy/pull/123", "upstream_sha": OLD}
        self.candidate = {"candidate_sha": "e" * 40, "upstream_sha": LATEST}

    def publish(self, current, previous=None, failure=None, release="v1.1.1"):
        writes, bodies = [], []
        def authenticated(*args):
            writes.append(args)
            if failure:
                raise failure
            if "--body-file" in args:
                bodies.append(Path(args[args.index("--body-file") + 1]).read_text())
            return "[]" if args[:3] == ("gh", "pr", "list") else self.previous["url"]
        with patch.dict(os.environ, GITHUB_RUN_ID="456"), \
             patch.object(self.publisher, "open_upgrade", return_value=current), \
             patch.object(self.publisher, "authenticated", side_effect=authenticated), \
             patch.object(self.publisher, "release_for_commit", return_value=release), \
             patch("sys.stdout", io.StringIO()):
            self.publisher.publish(self.candidate, previous)
        return writes, bodies

    def test_open_previous_days_pr_gets_exact_verified_candidate_with_lease_and_body_refresh(self):
        writes, bodies = self.publish(self.previous, self.previous)
        self.assertEqual(writes[0], ("git", "push",
                         f"--force-with-lease=refs/heads/{self.previous['branch']}:{self.previous['head']}",
                         "https://github.com/Mesh-LLM/skippy.git",
                         f"{self.candidate['candidate_sha']}:refs/heads/{self.previous['branch']}"))
        self.assertEqual(writes[1][:4], ("gh", "pr", "edit", "123"))
        self.assertEqual(len(writes), 2)
        self.assertIn(LATEST, bodies[0])
        self.assertIn("release `v1.1.1`", bodies[0])
        self.assertIn("https://github.com/ggml-org/llama.cpp/releases/tag/v1.1.1", bodies[0])
        self.assertEqual(writes[1][writes[1].index("--title") + 1],
                         f"Upgrade llama.cpp to v1.1.1 ({LATEST[:12]})")
        self.assertIn(self.previous["head"], bodies[0])

    def test_merged_previous_pr_creates_a_brand_new_pr_when_there_is_a_new_release(self):
        writes, bodies = self.publish(None)
        self.assertIn("release `v1.1.1`", bodies[0])
        self.assertEqual(writes[-1][writes[-1].index("--title") + 1],
                         f"Upgrade llama.cpp to v1.1.1 ({LATEST[:12]})")
        self.assertEqual(writes[0][:2], ("git", "push"))
        self.assertEqual(writes[0][-1], "e" * 40 + ":refs/heads/automation/llama-" + "e" * 12)
        self.assertEqual(writes[-1][:3], ("gh", "pr", "create"))
        self.assertFalse(any("--force" in arg for call in writes for arg in call))

    def test_manual_commit_without_a_release_is_labeled_explicitly(self):
        writes, bodies = self.publish(None, release=None)
        self.assertEqual(writes[-1][writes[-1].index("--title") + 1],
                         f"Upgrade llama.cpp to unreleased commit {LATEST[:12]}")
        self.assertIn(f"unreleased commit `{LATEST}`", bodies[0])
        self.assertIn("No published release tag matches this commit.", bodies[0])

    def test_closed_advanced_or_replaced_pr_cannot_be_overwritten(self):
        for current in (None, {**self.previous, "head": "f" * 40},
                        {**self.previous, "number": 999}, {**self.previous, "upstream_sha": LATEST}):
            with self.subTest(current=current), patch.object(self.publisher, "authenticated") as write:
                with patch.object(self.publisher, "open_upgrade", return_value=current):
                    with self.assertRaisesRegex(ValueError, "changed or closed"):
                        self.publisher.publish(self.candidate, self.previous)
                write.assert_not_called()

    def test_new_pr_appearing_during_ci_requires_resolution_again(self):
        with self.assertRaisesRegex(ValueError, "appeared during validation"):
            self.publish(self.previous)

    def test_retry_after_own_push_only_refreshes_same_pr_and_never_repushes(self):
        current = {**self.previous, "head": self.candidate["candidate_sha"], "upstream_sha": LATEST}
        writes, _ = self.publish(current, self.previous)
        self.assertEqual(len(writes), 1)
        self.assertEqual(writes[0][:4], ("gh", "pr", "edit", "123"))

    def test_failed_lease_cannot_fall_through_to_pr_edit_or_creation(self):
        with self.assertRaisesRegex(RuntimeError, "stale lease"):
            self.publish(self.previous, self.previous, RuntimeError("stale lease"))

    def test_release_lookup_failure_does_not_push_or_edit_the_pr(self):
        with patch.object(self.publisher, "open_upgrade", return_value=self.previous), \
             patch.object(self.publisher, "release_for_commit", side_effect=RuntimeError("API unavailable")), \
             patch.object(self.publisher, "authenticated") as write:
            with self.assertRaisesRegex(RuntimeError, "API unavailable"):
                self.publisher.publish(self.candidate, self.previous)
        write.assert_not_called()

    def test_real_git_lease_rejects_repair_pushed_after_snapshot(self):
        with tempfile.TemporaryDirectory() as tmp:
            directory = Path(tmp)
            root, base, previous = fixture(directory)
            remote = directory / "remote.git"
            git(directory, "clone", "--bare", str(root), str(remote))
            (root / PIN).write_text(LATEST + "\n")
            candidate = commit(root, "qualified next release")
            git(root, "checkout", previous["branch"])
            (root / "llama_cpp/patches/concurrent.patch").write_text("new manual repair\n")
            newer = commit(root, "repair during CI")
            git(root, "push", str(remote), f"HEAD:refs/heads/{previous['branch']}")
            with self.assertRaises(subprocess.CalledProcessError):
                git(root, "push", f"--force-with-lease=refs/heads/{previous['branch']}:{previous['head']}",
                    str(remote), f"{candidate}:refs/heads/{previous['branch']}")
            self.assertEqual(git(remote, "rev-parse", previous["branch"]), newer)


if __name__ == "__main__":
    unittest.main()
