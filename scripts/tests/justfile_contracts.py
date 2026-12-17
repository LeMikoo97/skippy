"""Offline contracts for Justfile recipes that depend on Git state."""

import os
import shutil
import subprocess
import tempfile
import unittest
from pathlib import Path


ROOT = Path(__file__).resolve().parents[2]
NO_CHANGED_CRATES = "test-changed: no changed crates under crates/"


class TestChangedRecipe(unittest.TestCase):
    def setUp(self):
        sandbox = tempfile.TemporaryDirectory()
        self.addCleanup(sandbox.cleanup)
        self.root = Path(sandbox.name) / "checkout"
        for path in ("Justfile", "ci/automation.just", "ci/inference.just",
                     "scripts/lib/macos-deployment-target.txt"):
            target = self.root / path
            target.parent.mkdir(parents=True, exist_ok=True)
            shutil.copyfile(ROOT / path, target)

        self.src = self.root / "crates/demo/src"
        self.src.mkdir(parents=True)
        (self.src.parent / "Cargo.toml").write_text('[package]\nname = "demo"\n')
        (self.src / "lib.rs").touch()

        self.bin_dir = Path(sandbox.name) / "bin"
        self.bin_dir.mkdir()
        self.cargo_log = Path(sandbox.name) / "cargo-args.log"
        self.stub("cargo", 'printf "%s\\n" "$@" > "$FAKE_CARGO_LOG"')
        # Keep the caller's Git checkout, hooks and signing settings out of the fixture.
        self.env = {
            **{k: v for k, v in os.environ.items() if not k.startswith("GIT_")},
            "GIT_CONFIG_GLOBAL": os.devnull,
            "GIT_CONFIG_SYSTEM": os.devnull,
            "PATH": f"{self.bin_dir}{os.pathsep}{os.environ['PATH']}",
            "FAKE_CARGO_LOG": str(self.cargo_log),
        }
        self.git("init", "-q")
        self.git("add", "-A")
        self.git("-c", "user.name=Fixture", "-c", "user.email=fixture@example.com",
                 "commit", "-qm", "fixture")

    def stub(self, name, body):
        executable = self.bin_dir / name
        executable.write_text(f"#!/bin/sh\n{body}\n")
        executable.chmod(0o755)

    def git(self, *args):
        subprocess.run(["git", *args], cwd=self.root, env=self.env, check=True)

    def run_test_changed(self, *args):
        return subprocess.run(["just", "test-changed", *args], cwd=self.root,
                              env=self.env, capture_output=True, text=True)

    def assert_discovery_failed(self, result):
        self.assertNotEqual(result.returncode, 0)
        self.assertNotIn("no changed crates", result.stdout + result.stderr)
        self.assertFalse(self.cargo_log.exists())

    def test_missing_base_fails_discovery(self):
        result = self.run_test_changed("base=does-not-exist")
        self.assert_discovery_failed(result)
        self.assertIn("does-not-exist", result.stderr)

    def test_failed_untracked_discovery_stops_before_testing_tracked_changes(self):
        (self.src / "lib.rs").write_text("pub fn changed() {}\n")
        self.env["REAL_GIT"] = shutil.which("git")
        self.stub("git", 'if [ "$1" = ls-files ]; then echo "ls-files failed" >&2; exit 1; fi\n'
                         'exec "$REAL_GIT" "$@"')
        result = self.run_test_changed("HEAD")
        self.assert_discovery_failed(result)
        self.assertIn("ls-files failed", result.stderr)

    def test_clean_checkout_against_head_reports_no_changed_crates(self):
        result = self.run_test_changed("base=HEAD")
        self.assertEqual(result.returncode, 0, result.stderr)
        self.assertIn(NO_CHANGED_CRATES, result.stdout)
        self.assertFalse(self.cargo_log.exists())

    def test_change_outside_crates_does_not_run_cargo(self):
        (self.root / "README.md").write_text("changed\n")
        result = self.run_test_changed()
        self.assertEqual(result.returncode, 0, result.stderr)
        self.assertIn(NO_CHANGED_CRATES, result.stdout)
        self.assertFalse(self.cargo_log.exists())

    def test_modified_crate_file_runs_cargo_test_for_that_crate(self):
        (self.src / "lib.rs").write_text("pub fn changed() {}\n")
        self.assert_cargo_test_requested()

    def test_untracked_crate_file_runs_cargo_test_for_that_crate(self):
        (self.src / "extra.rs").touch()
        self.assert_cargo_test_requested()

    def assert_cargo_test_requested(self):
        result = self.run_test_changed("HEAD")
        self.assertEqual(result.returncode, 0, result.stderr)
        self.assertNotIn(NO_CHANGED_CRATES, result.stdout)
        self.assertEqual(self.cargo_log.read_text().splitlines(), ["test", "-p", "demo"])


if __name__ == "__main__":
    unittest.main()
