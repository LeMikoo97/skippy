"""Export rebased core repairs and prove their queue replays without private Git objects."""

import shutil

from .ci_artifacts import write_json
from .ci_process import command
from .upgrade_source import PIN, git, validate_sha


def normalize_core(checkout, native):
    patches = checkout / "llama_cpp/patches"
    paths = sorted(patches.glob("*.patch"))
    models = patches / "model_support"
    if models.exists():
        for name in (models / "series").read_text().splitlines():
            if not name or "/" in name or "\\" in name:
                raise ValueError("invalid model support patch series member")
            paths.append(models / name)
    upstream = validate_sha((checkout / PIN).read_text().strip())
    git(native, "merge-base", "--is-ancestor", upstream, "HEAD")
    commits = git(native, "rev-list", "--reverse", f"{upstream}..HEAD").splitlines()
    if len(commits) != len(paths):
        raise ValueError("prepared core history does not match the ordered patch queue")
    # git am may have used old intermediate blobs during a three-way rebase.
    # Export each actual applied commit, preserving its author/message/date and
    # queue position, so later consumers need only the selected upstream history.
    # Generated shards remain exclusively owned by the compiler generator.
    for path, commit in zip(paths, commits):
        if len(git(native, "rev-list", "--parents", "-n1", commit).split()) != 2:
            raise ValueError("prepared core patch history must be linear")
        mail = command(["git", "-C", str(native), "format-patch", "--full-index", "--no-signature",
                        "-1", "--stdout", commit], capture_stdout=True)
        path.write_text(mail, encoding="utf-8")


def verify_replay(checkout, native):
    upstream = validate_sha((checkout / PIN).read_text().strip())
    expected = validate_sha(git(native, "rev-parse", "HEAD"))
    scratch = checkout / "target/llama-regeneration"
    (scratch / "cold-replay.json").unlink(missing_ok=True)
    cold = scratch / "cold-replay"
    shutil.rmtree(cold, ignore_errors=True)
    cold.mkdir(parents=True)
    git(cold, "init", "--quiet")
    git(cold, "remote", "add", "origin", str(native))
    # Fetch only upstream's reachable history. A local clone/alternates would
    # also admit cached patch-result blobs and reproduce the preparation blind spot.
    git(cold, "fetch", "--no-tags", "origin", upstream, timeout=600)
    git(cold, "checkout", "--detach", upstream)
    command(["just", "--justfile", str(checkout / "Justfile"), "llama-prepare"],
            cwd=checkout, overrides={"LLAMA_WORKDIR": str(cold), "LLAMA_UPSTREAM_URL": str(native),
                                     "LLAMA_PIN_FILE": str(checkout / PIN),
                                     "LLAMA_PATCH_DIR": str(checkout / "llama_cpp/patches")}, timeout=3600)
    actual = validate_sha(git(cold, "rev-parse", "HEAD"))
    if actual != expected:
        raise ValueError("cold patch replay differs from the prepared native source identity")
    write_json(scratch / "cold-replay.json", {"upstream_sha": upstream, "patched_sha": actual,
                                              "tree_sha": git(cold, "rev-parse", "HEAD^{tree}")})
