# skippy-subprocess

`skippy-subprocess` provides bounded supervision for tuning trials and native GPU
measurement helpers. It is a library only. Its normal dependencies are thiserror, libc
on Unix, and windows-sys on Windows.

It owns:

- Supervision of cooperative child trees (`supervise`, `supervise_raw`,
  `supervise_with_probe`, `supervise_projected`, `supervise_inherited`):
  deadlines, readiness probes, bounded output capture, secret redaction
  (`Value::Secret`), and cleanup. Unix children keep their inherited process
  group. Windows children start suspended and join a kill-on-close job.
- `spawn_owned`: the same tree ownership for a plain `Command` whose caller
  manages its own I/O and lifetime. On Windows the job dies with this process.
- `retained`: supervision of several long-lived members under one coordinator,
  with recovery and shutdown reporting.
- `interrupt`: the process-wide SIGINT/SIGTERM (or console control) scope whose
  `Cancellation` stops supervised children.

Child supervision is available on Linux, macOS, and Windows. On other Unix
targets, including iOS, requests to spawn supervised children return an
unsupported operation error before launching a child.

Run the library tests with `just process-supervision-test`.
