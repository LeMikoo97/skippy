"""Offline release selection and early-exit contracts for evening upgrades."""

import importlib.util
import io
import json
import os
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from lib import upgrade_resolution

SPEC = importlib.util.spec_from_file_location(
    "upgrade_source_command", Path(__file__).resolve().parents[1] / "upgrade-source.py")
SOURCE = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(SOURCE)
CURRENT = "a" * 40
NEW = "b" * 40
PREVIOUS = {"number": 123, "branch": "automation/llama-" + CURRENT[:12], "head": NEW,
            "url": "https://github.com/Mesh-LLM/skippy/pull/123", "upstream_sha": NEW}


class Resolution(unittest.TestCase):
    def resolve(self, current=CURRENT, latest=CURRENT, force="false", upstream=None, existing=None):
        previous = Path.cwd()
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            pin = root / "llama_cpp/upstream.txt"
            pin.parent.mkdir()
            pin.write_text(current + "\n")
            result = root / "outputs"
            try:
                os.chdir(root)
                with patch.dict(os.environ, GITHUB_OUTPUT=str(result)), \
                     patch.object(SOURCE, "latest", return_value=latest) as release, \
                     patch.object(SOURCE, "open_upgrade", return_value=existing) as lookup, \
                     patch.object(SOURCE, "admit_continuation", side_effect=lambda pr: pr), \
                     patch("sys.stdout", io.StringIO()) as stdout:
                    SOURCE.resolve(upstream, force)
                outputs = dict(line.split("=", 1) for line in result.read_text().splitlines())
                return outputs, stdout.getvalue(), release, lookup
            finally:
                os.chdir(previous)

    def test_already_latest_stops_before_any_pr_lookup(self):
        outputs, log, release, lookup = self.resolve()
        release.assert_called_once_with()
        lookup.assert_not_called()
        self.assertEqual(outputs, {"upstream_sha": CURRENT, "changed": "false", "validate": "false"})
        self.assertIn("Already pinned", log)
        self.assertIn("stopping before candidate preparation", log)

    def test_new_release_admits_existing_full_ci_and_publication_path(self):
        outputs, _, _, lookup = self.resolve(latest=NEW)
        lookup.assert_called_once_with()
        self.assertEqual(outputs, {"upstream_sha": NEW, "changed": "true", "validate": "true"})

    def test_open_pr_continues_for_same_or_newer_release(self):
        for selected in (NEW, "c" * 40):
            with self.subTest(selected=selected):
                outputs, _, _, lookup = self.resolve(latest=selected, existing=PREVIOUS)
                lookup.assert_called_once_with()
                self.assertEqual(json.loads(outputs.pop("continuation")), PREVIOUS)
                self.assertEqual(outputs, {"existing_pr": PREVIOUS["url"], "upstream_sha": selected,
                                           "changed": "true", "validate": "true"})

    def test_main_latest_stops_even_with_an_open_previous_pr(self):
        outputs, _, _, lookup = self.resolve(existing=PREVIOUS)
        lookup.assert_not_called()
        self.assertEqual(outputs["validate"], "false")

    def test_explicit_manual_force_check_validates_without_publication(self):
        outputs, _, _, lookup = self.resolve(force="true")
        lookup.assert_called_once_with()
        self.assertEqual(outputs, {"upstream_sha": CURRENT, "changed": "false", "validate": "true"})

    def test_explicit_unchanged_sha_needs_neither_release_nor_pr_api(self):
        outputs, _, release, lookup = self.resolve(upstream=CURRENT)
        release.assert_not_called()
        lookup.assert_not_called()
        self.assertEqual(outputs["validate"], "false")

    def test_invalid_pins_fail_closed(self):
        for args in ({"current": "main"}, {"latest": "latest"}):
            with self.subTest(args=args), self.assertRaisesRegex(ValueError, "complete lowercase Git"):
                self.resolve(**args)

    def test_latest_release_uses_published_time_and_peeled_immutable_tag(self):
        releases = "2026-11-28T01:00:00Z\tb12780\n2026-11-27T23:00:00Z\tb12779\n"
        for annotated in (False, True):
            with self.subTest(annotated=annotated):
                target = f"{CURRENT}\trefs/tags/b12780\n"
                if annotated:
                    target += f"{NEW}\trefs/tags/b12780^{{}}\n"
                with patch.object(upgrade_resolution, "gh", return_value=releases), \
                     patch.object(upgrade_resolution, "command", return_value=target) as remote:
                    self.assertEqual(upgrade_resolution.latest(), NEW if annotated else CURRENT)
                self.assertEqual(remote.call_args.args[0][-2:],
                                 ["refs/tags/b12780", "refs/tags/b12780^{}"])


class ReleaseLabel(unittest.TestCase):
    def release(self, tag, date="2026-12-05T00:00:00Z", draft=False):
        return {"tagName": tag, "publishedAt": date, "isDraft": draft}

    def lookup(self, refs, releases):
        result = {"data": {"repository": {f"release{i}": r for i, r in enumerate(releases)}}}
        with patch.object(upgrade_resolution, "command", return_value=refs), \
             patch.object(upgrade_resolution, "gh", return_value=json.dumps(result)) as api:
            label = upgrade_resolution.release_for_commit(CURRENT)
        return label, api

    def test_label_matches_qualified_commit_instead_of_newest_release(self):
        refs = f"{CURRENT}\trefs/tags/b12780\n{NEW}\trefs/tags/v1.1.1\n"
        label, api = self.lookup(refs, [self.release("b12780")])
        self.assertEqual(label, "b12780")
        self.assertNotIn("v1.1.1", api.call_args.args[-1])

    def test_annotated_tags_use_peeled_commits_and_accept_semantic_versions(self):
        refs = f"{NEW}\trefs/tags/v1.1.1\n{CURRENT}\trefs/tags/v1.1.1^{{}}\n"
        self.assertEqual(self.lookup(refs, [self.release("v1.1.1")])[0], "v1.1.1")
        # A tag object's SHA is never evidence of its target commit.
        refs = f"{CURRENT}\trefs/tags/v1.1.1\n{NEW}\trefs/tags/v1.1.1^{{}}\n"
        self.assertIsNone(self.lookup(refs, [self.release("v1.1.1")])[0])

    def test_only_published_releases_are_used_and_newest_matching_alias_wins(self):
        refs = f"{CURRENT}\trefs/tags/b12780\n{CURRENT}\trefs/tags/private-tag\n{CURRENT}\trefs/tags/v1.1.1\n"
        self.assertIsNone(self.lookup(refs, [None, self.release("private-tag", draft=True),
                                           self.release("v1.1.1", date=None)])[0])
        releases = [self.release("b12780", "2026-11-28T00:00:00Z"), None, self.release("v1.1.1")]
        self.assertEqual(self.lookup(refs, releases)[0], "v1.1.1")

    def test_untagged_manual_commit_needs_no_release_api(self):
        label, api = self.lookup(f"{NEW}\trefs/tags/v1.1.1\n", [])
        self.assertIsNone(label)
        api.assert_not_called()

    def test_api_failure_is_not_mislabeled_as_an_unreleased_commit(self):
        with patch.object(upgrade_resolution, "command", return_value=f"{CURRENT}\trefs/tags/v1.1.1\n"), \
             patch.object(upgrade_resolution, "gh", return_value=json.dumps({"errors": [{"message": "unavailable"}]})):
            with self.assertRaisesRegex(ValueError, "could not verify"):
                upgrade_resolution.release_for_commit(CURRENT)


class ExistingUpgrade(unittest.TestCase):
    def pull(self, **changes):
        return {"headRefName": "automation/llama-" + CURRENT[:12], "headRefOid": NEW,
                "baseRefName": "main", "isCrossRepository": False,
                "number": 123, "author": {"login": "i386", "is_bot": False},
                "url": "https://github.com/Mesh-LLM/skippy/pull/123", **changes}

    def find(self, pull, pin=NEW):
        def gh(*args, **_options):
            if args[:2] == ("pr", "list"):
                return json.dumps([pull])
            self.assertEqual(args[-1],
                             f"/repos/Mesh-LLM/skippy/contents/llama_cpp/upstream.txt?ref={NEW}")
            return pin
        with patch.object(upgrade_resolution, "gh", side_effect=gh) as api:
            result = upgrade_resolution.open_upgrade()
        return result, api

    def test_repair_and_merge_commits_reuse_the_original_pr_branch(self):
        pull = self.pull()
        result, api = self.find(pull)
        self.assertEqual(result, {**PREVIOUS, "author": pull["author"]})
        self.assertEqual(api.call_count, 2)

    def test_previous_days_upstream_pin_selects_the_same_pr(self):
        result, _ = self.find(self.pull(), pin=CURRENT)
        self.assertEqual(result["url"], PREVIOUS["url"])
        self.assertEqual(result["upstream_sha"], CURRENT)

    def test_forks_and_other_branches_cannot_suppress_upgrades(self):
        for change in ({"isCrossRepository": True}, {"isCrossRepository": None},
                       {"baseRefName": "other"}, {"headRefName": "unrelated"}):
            with self.subTest(change=change):
                result, api = self.find(self.pull(**change))
                self.assertIsNone(result)
                self.assertEqual(api.call_count, 1)

    def test_malformed_automation_identity_still_fails_closed(self):
        for change in ({"headRefName": "automation/llama-not-a-hash"},
                       {"headRefOid": "main"}, {"url": "https://github.com/other/repo/pull/123"}):
            with self.subTest(change=change), self.assertRaises(ValueError):
                self.find(self.pull(**change))

    def test_multiple_open_upgrade_prs_fail_without_choosing_or_creating_another(self):
        with patch.object(upgrade_resolution, "gh", side_effect=[
                json.dumps([self.pull(), self.pull(number=124, url=PREVIOUS["url"][:-3] + "124")]), NEW, NEW]):
            with self.assertRaisesRegex(ValueError, "multiple open"):
                upgrade_resolution.open_upgrade()

    def test_closed_or_merged_pr_is_not_selected(self):
        with patch.object(upgrade_resolution, "gh", return_value="[]") as api:
            self.assertIsNone(upgrade_resolution.open_upgrade())
        self.assertIn("open", api.call_args.args)


class Admission(unittest.TestCase):
    def admit(self, author, response):
        with patch.object(upgrade_resolution, "gh", return_value=json.dumps(response)) as api:
            result = upgrade_resolution.admit_continuation({**PREVIOUS, "author": author})
        return result, api

    def test_collaborator_admission_requires_write_permission(self):
        for permission in ("admin", "maintain", "write"):
            result, api = self.admit({"login": "i386", "is_bot": False}, {"permission": permission})
            self.assertEqual(result, PREVIOUS)
            self.assertEqual(api.call_args.args[-1], "/repos/Mesh-LLM/skippy/collaborators/i386/permission")
        for permission in ("read", "none"):
            with self.assertRaisesRegex(ValueError, "trusted collaborator"):
                self.admit({"login": "visitor", "is_bot": False}, {"permission": permission})

    def test_publisher_app_identity_is_checked_for_graphql_and_rest_logins(self):
        def pull(slug="skippy-publisher", bot=123, head=NEW):
            return {"state": "open", "head": {"sha": head},
                    "user": {"login": slug + "[bot]", "type": "Bot", "id": bot}}
        with patch.dict(os.environ, SKIPPY_UPGRADE_APP_BOT_ID="123"):
            for login in ("app/skippy-publisher", "skippy-publisher[bot]"):
                result, api = self.admit({"login": login, "is_bot": True}, pull())
                self.assertEqual(result, PREVIOUS)
                self.assertEqual(api.call_args.args[-1], "/repos/Mesh-LLM/skippy/pulls/123")
            with self.assertRaisesRegex(ValueError, "configured publisher App"):
                self.admit({"login": "app/other", "is_bot": True}, pull("other", 999))
            with self.assertRaisesRegex(ValueError, "changed during author admission"):
                self.admit({"login": "app/skippy-publisher", "is_bot": True}, pull(head=CURRENT))
        with patch.dict(os.environ, SKIPPY_UPGRADE_APP_BOT_ID=""):
            with self.assertRaisesRegex(ValueError, "configured publisher App"):
                self.admit({"login": "app/skippy-publisher", "is_bot": True}, pull())


if __name__ == "__main__":
    unittest.main()
