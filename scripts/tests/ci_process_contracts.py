"""Exercise bounded build and qualification process cleanup."""

import os
import subprocess
import sys
import unittest
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import MagicMock, Mock, patch

from lib.ci_process import command, command_logs, force_stop, graceful_stop, group_alive, stop


class CommandCleanupContract(unittest.TestCase):
    def test_descendant_termination_requires_a_successful_exit(self):
        for exit_code in (0, 1):
            with (
                self.subTest(exit_code=exit_code),
                patch("lib.ci_process.start") as start,
                patch("lib.ci_process.group_alive", return_value=True),
                patch("lib.ci_process.force_stop") as terminate,
                patch("lib.ci_process.stop") as stop,
            ):
                child = MagicMock(returncode=exit_code)
                child.wait.return_value = exit_code
                start.return_value.__enter__.return_value = child
                if exit_code == 0:
                    command(["fixture"], terminate_descendants=True)
                    terminate.assert_called_once_with(child)
                    stop.assert_not_called()
                else:
                    with self.assertRaises(subprocess.CalledProcessError):
                        command(["fixture"], terminate_descendants=True)
                    terminate.assert_not_called()
                    stop.assert_called_once_with(child)

    def test_logged_command_preserves_descendant_termination(self):
        with (
            TemporaryDirectory() as directory,
            command_logs(Path(directory)),
            patch("lib.ci_process.start") as start,
            patch("lib.ci_process.group_alive", return_value=True),
            patch("lib.ci_process.force_stop") as terminate,
        ):
            child = MagicMock(returncode=0)
            child.wait.return_value = 0
            start.return_value.__enter__.return_value = child
            command(["fixture"], terminate_descendants=True)
            terminate.assert_called_once_with(child)
            self.assertEqual(Path(start.call_args.kwargs["stdout"].name).name, "step-001.log")

    @unittest.skipUnless(os.name == "nt", "requires a Windows job object")
    def test_successful_build_drains_a_detached_descendant(self):
        spawn = (
            "import subprocess, sys;"
            "subprocess.Popen([sys.executable, '-c', 'import time; time.sleep(60)'],"
            " creationflags=subprocess.DETACHED_PROCESS,"
            " stdin=subprocess.DEVNULL, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)"
        )
        with patch("lib.ci_process.force_stop", wraps=force_stop) as terminate:
            command([sys.executable, "-c", spawn], timeout=30, terminate_descendants=True)
        terminate.assert_called_once()


@unittest.skipIf(os.name == "nt", "Unix process-group behavior")
class ProcessGroupContract(unittest.TestCase):
    def test_stop_reaps_child_when_group_disappears_after_poll(self):
        child = Mock(pid=1234)
        child.poll.return_value = None
        with patch("lib.ci_process.os.killpg", side_effect=[None, None, ProcessLookupError]):
            stop(child)
        child.wait.assert_called_once_with(timeout=10)

    def test_exit_during_permission_probe_allows_an_empty_or_zombie_group(self):
        for rows in ("", f"1234 {os.getuid()} Z\n"):
            with self.subTest(rows=rows):
                child = Mock(pid=1234)
                child.poll.side_effect = [None, 0]
                with patch("lib.ci_process.os.killpg", side_effect=PermissionError), \
                        patch("lib.ci_process.subprocess.check_output", return_value=rows):
                    self.assertFalse(group_alive(child))

    def test_exit_during_permission_probe_keeps_live_descendants_visible(self):
        child = Mock(pid=1234)
        child.poll.side_effect = [None, 0]
        with patch("lib.ci_process.os.killpg", side_effect=PermissionError), \
                patch("lib.ci_process.subprocess.check_output", return_value=f"1234 {os.getuid()} S\n"):
            self.assertTrue(group_alive(child))

    def test_permission_error_for_a_running_child_reads_whose_the_group_is(self):
        # Darwin answers EPERM for a group whose members are exiting, before poll() sees the exit.
        child = Mock(pid=1234)
        child.poll.return_value = None
        for rows, alive in ((f"1234 {os.getuid()} R\n", True), (f"1234 {os.getuid() + 1} S\n", False)):
            with self.subTest(rows=rows), patch("lib.ci_process.os.killpg", side_effect=PermissionError), \
                    patch("lib.ci_process.subprocess.check_output", return_value=rows):
                self.assertEqual(group_alive(child), alive)

    def test_a_refused_stop_signal_is_an_error_only_while_a_process_of_ours_can_run(self):
        # The leader has exited, so killpg answers EPERM; what is left in the group decides.
        for stopper in (graceful_stop, force_stop):
            for state in ("S", "Z"):
                child = Mock(pid=1234)
                with self.subTest(stopper=stopper.__name__, state=state), \
                        patch("lib.ci_process.os.killpg", side_effect=PermissionError), \
                        patch("lib.ci_process.subprocess.check_output", return_value=f"1234 {os.getuid()} {state}\n"):
                    if state == "S":
                        with self.assertRaises(PermissionError):
                            stopper(child)
                    else:
                        stopper(child)
                        if stopper is force_stop:
                            child.wait.assert_called_once_with(timeout=10)

    def test_stop_reaps_a_child_that_exited_before_its_signal_probe(self):
        # Darwin answers EPERM for a group whose only member just became a zombie,
        # so the group is gone while no poll has reaped the child yet.
        for exit_code in (0, 1, -15):
            with self.subTest(exit_code=exit_code):
                child = Mock(pid=1234, returncode=None)
                child.poll.return_value = None
                child.wait.return_value = exit_code
                with patch("lib.ci_process.group_alive", side_effect=[True, False]), \
                        patch("lib.ci_process.graceful_stop"), \
                        patch("lib.ci_process.force_stop") as forced:
                    stop(child)
                child.wait.assert_called_once_with(timeout=10)
                forced.assert_not_called()

    def test_stop_waits_for_a_group_that_is_still_alive_after_the_signal(self):
        child = Mock(pid=1234, returncode=None)
        with patch("lib.ci_process.group_alive", side_effect=[True, True, False]), \
                patch("lib.ci_process.time.sleep"), \
                patch("lib.ci_process.graceful_stop") as signalled, \
                patch("lib.ci_process.force_stop") as forced:
            stop(child)
        signalled.assert_called_once_with(child)
        child.wait.assert_called_once_with(timeout=10)
        forced.assert_not_called()


if __name__ == "__main__":
    unittest.main()
