"""Bounded child processes for build and qualification commands."""

import os
import queue
import selectors
import signal
import subprocess
import threading
import time
from contextlib import contextmanager
from contextvars import ContextVar

DEADLINE = ContextVar("command_deadline", default=None)
LOGS = ContextVar("command_logs", default=None)


@contextmanager
def time_budget(seconds):
    deadline = time.monotonic() + seconds
    previous = DEADLINE.get()
    token = DEADLINE.set(min(previous, deadline) if previous is not None else deadline)
    try:
        yield
    finally:
        DEADLINE.reset(token)


@contextmanager
def command_logs(directory):
    directory.mkdir(parents=True, exist_ok=True)
    token = LOGS.set([directory, 0])
    try:
        yield
    finally:
        LOGS.reset(token)


def environment(overrides=None):
    result = os.environ.copy()
    result.update(overrides or {})
    return result


def start(args, overrides=None, **streams):
    inherit_env = streams.pop("inherit_env", True)
    env = environment(overrides) if inherit_env else overrides
    if os.name == "nt":
        from .windows_job import JobProcess
        return JobProcess(args, env=env, **streams)
    return subprocess.Popen(args, env=env, start_new_session=True, **streams)


def graceful_stop(child):
    if os.name == "nt":
        child.graceful_stop()
    else:
        try:
            os.killpg(child.pid, signal.SIGTERM)
        except ProcessLookupError:
            pass
        except PermissionError:
            # A recycled pgid, or a group whose members are all exiting, cannot be
            # signalled; that is only an error while a process of ours is still in it.
            if live_member(child.pid):
                raise


def force_stop(child):
    if os.name == "nt":
        child.force_stop()
    else:
        try:
            os.killpg(child.pid, signal.SIGKILL)
        except ProcessLookupError:
            pass
        except PermissionError:
            if live_member(child.pid):
                raise
    child.wait(timeout=10)


def live_member(group):
    """Whether a process of ours that can still run is in `group`. Zombies cannot
    execute, and a process of another user's means the pgid was recycled."""
    rows = subprocess.check_output(
        ["ps", "-axo", "pgid=,uid=,stat="], timeout=5, text=True, env=environment(),
    )
    uid = os.getuid()
    for row in rows.splitlines():
        pgid, owner, state = row.split(None, 2)
        if int(pgid) == group and int(owner) == uid and not state.startswith(("Z", "X")):
            return True
    return False


def group_alive(child):
    exited = child.poll() is not None
    if os.name == "nt":
        return child.group_alive()
    try:
        os.killpg(child.pid, 0)
    except ProcessLookupError:
        return False
    except PermissionError:
        # Darwin answers EPERM for a group whose members are all exiting, which can
        # happen between the poll above and the signal, as well as for a recycled pgid.
        return live_member(child.pid)
    if not exited:
        return True
    # A group containing only unreaped descendants can still be visible to killpg.
    return live_member(child.pid)


def stop(child):
    """Wait for graceful termination and fail if forced cleanup was needed."""
    if not group_alive(child):
        child.wait(timeout=10)
        return
    try:
        graceful_stop(child)
    except OSError:
        if group_alive(child):
            force_stop(child)
            raise
    deadline = time.monotonic() + 20
    while time.monotonic() < deadline:
        child.poll()
        if not group_alive(child):
            child.wait(timeout=10)
            return
        time.sleep(0.05)
    force_stop(child)
    raise RuntimeError("child process group required forced shutdown")


@contextmanager
def cancel_on_signal():
    def cancel(signum, _frame):
        raise KeyboardInterrupt(f"received signal {signum}")

    handlers = {sig: signal.signal(sig, cancel) for sig in (signal.SIGINT, signal.SIGTERM)}
    try:
        yield
    finally:
        for sig, handler in handlers.items():
            signal.signal(sig, handler)


def captured_unix(child, deadline, limit):
    descriptor = child.stdout.fileno()
    output = bytearray()
    with selectors.DefaultSelector() as selector:
        selector.register(descriptor, selectors.EVENT_READ)
        while True:
            if not selector.select(timeout=max(0, deadline - time.monotonic())):
                raise subprocess.TimeoutExpired(child.args, 0)
            data = os.read(descriptor, min(65536, limit + 1 - len(output)))
            if not data:
                return bytes(output)
            output.extend(data)
            if len(output) > limit:
                raise ValueError(f"captured stdout exceeded limit: {child.args[0]}")


def captured(child, deadline, limit):
    if os.name != "nt":
        return captured_unix(child, deadline, limit)
    result = queue.Queue(maxsize=1)

    def read():
        try:
            result.put(child.stdout.read(limit + 1))
        except OSError as error:
            result.put(error)

    reader = threading.Thread(target=read, daemon=True)
    reader.start()
    try:
        output = result.get(timeout=max(0, deadline - time.monotonic()))
    except queue.Empty:
        raise subprocess.TimeoutExpired(child.args, 0) from None
    if isinstance(output, Exception):
        raise output
    if len(output) > limit:
        raise ValueError(f"captured stdout exceeded limit: {child.args[0]}")
    return output


def command(args, timeout=180, overrides=None, capture_stdout=False, cwd=None, *,
            limit=16 * 1024 * 1024, raw=False, inherit_env=True, stdout=None, stderr=None,
            terminate_descendants=False):
    if DEADLINE.get() is not None:
        timeout = min(timeout, DEADLINE.get() - time.monotonic())
        if timeout <= 0:
            raise subprocess.TimeoutExpired(args, 0)
    logs = LOGS.get()
    if logs is not None and not capture_stdout and stdout is None and stderr is None:
        logs[1] += 1
        path = logs[0] / f"step-{logs[1]:03d}.log"
        print(f"Verification step {logs[1]}: {args[0]} (log: {path})", flush=True)
        with path.open("wb") as stream:
            return command(args, timeout=timeout, overrides=overrides, cwd=cwd, limit=limit,
                           raw=raw, inherit_env=inherit_env, stdout=stream, stderr=subprocess.STDOUT,
                           terminate_descendants=terminate_descendants)
    deadline = time.monotonic() + timeout
    with start(args, overrides, cwd=cwd, inherit_env=inherit_env,
               stdout=subprocess.PIPE if capture_stdout else stdout, stderr=stderr) as child:
        completed = False
        try:
            output = captured(child, deadline, limit) if capture_stdout else None
            completed = child.wait(timeout=max(0, deadline - time.monotonic())) == 0
        finally:
            if group_alive(child):
                if completed and terminate_descendants:
                    force_stop(child)
                else:
                    stop(child)
        if child.returncode:
            raise subprocess.CalledProcessError(child.returncode, args)
        if output is not None:
            return output if raw else output.decode("utf-8")
    return None


def capture(args):
    return command(args, capture_stdout=True)
