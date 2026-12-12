"""Resolve published upstream pins and find existing upgrade and repair PRs."""

import json
import os
import re

from .ci_process import command
from .upgrade_source import validate_sha

REPO = "Mesh-LLM/skippy"


def gh(*args, timeout=180):
    token = os.environ.get("GH_TOKEN")
    env = {"GH_TOKEN": token} if token else None
    return command(["gh", *args], overrides=env, timeout=timeout, capture_stdout=True)


def open_upgrade():
    pulls = json.loads(gh("pr", "list", "--repo", REPO, "--state", "open", "--base", "main",
                          "--limit", "1000", "--json", "number,author,headRefName,headRefOid,baseRefName,url,isCrossRepository"))
    if not isinstance(pulls, list) or len(pulls) >= 1000:
        raise ValueError("open PR query may be truncated")
    found = []
    for pr in pulls:
        branch = pr["headRefName"]
        if (pr.get("isCrossRepository") is not False or pr["baseRefName"] != "main"
                or not branch.startswith("automation/llama-")):
            continue
        oid = validate_sha(pr["headRefOid"])
        url = pr["url"]
        # The publisher names the branch after its initial candidate. Repairs and
        # main merges advance the head while retaining that branch and PR.
        if (not re.fullmatch(r"automation/llama-[0-9a-f]{12}", branch)
                or type(pr["number"]) is not int or pr["number"] <= 0
                or url != f"https://github.com/{REPO}/pull/{pr['number']}"):
            raise ValueError("open upgrade PR has invalid automation branch identity")
        pin = gh("api", "-H", "Accept: application/vnd.github.raw+json",
                 f"/repos/{REPO}/contents/llama_cpp/upstream.txt?ref={oid}").strip()
        found.append({"number": pr["number"], "branch": branch, "head": oid,
                      "url": url, "upstream_sha": validate_sha(pin), "author": pr["author"]})
    if len(found) > 1:
        raise ValueError("multiple open llama upgrade PRs; select one continuing PR before upgrading")
    return found[0] if found else None


def admit_continuation(pr):
    """Native work may inherit repairs only from a collaborator or our publisher App."""
    author = pr["author"]
    login = author["login"]
    if author.get("is_bot") is True:
        match = re.fullmatch(r"(?:app/([A-Za-z0-9-]+)|([A-Za-z0-9-]+)\[bot\])", login)
        if not match:
            raise ValueError("invalid upgrade App author")
        expected = os.environ.get("SKIPPY_UPGRADE_APP_BOT_ID", "")
        if not re.fullmatch(r"[1-9][0-9]*", expected):
            raise ValueError("open upgrade PR was not authored by the configured publisher App")
        # Repository tokens cannot read private /apps/{slug} metadata. The
        # publisher preflight binds this protected bot ID to its authenticated App.
        current = json.loads(gh("api", f"/repos/{REPO}/pulls/{pr['number']}"))
        if current.get("state") != "open" or current["head"]["sha"] != pr["head"]:
            raise ValueError("open upgrade PR changed during author admission")
        user = current["user"]
        if (user.get("type") != "Bot" or str(user.get("id")) != expected
                or user["login"] != f"{match[1] or match[2]}[bot]"):
            raise ValueError("open upgrade PR was not authored by the configured publisher App")
    else:
        if not re.fullmatch(r"[A-Za-z0-9-]+", login):
            raise ValueError("invalid upgrade PR author")
        permission = json.loads(gh("api", f"/repos/{REPO}/collaborators/{login}/permission"))["permission"]
        if permission not in {"admin", "maintain", "write"}:
            raise ValueError("open upgrade PR author is not a trusted collaborator")
    return {key: value for key, value in pr.items() if key != "author"}


def latest():
    releases = gh("api", "--paginate", "/repos/ggml-org/llama.cpp/releases?per_page=100", "--jq",
                  ".[] | select(.draft == false and .published_at != null) | [.published_at, .tag_name] | @tsv",
                  timeout=600)
    latest_metadata = None
    for line in releases.splitlines():
        parts = line.split("\t")
        if len(parts) != 2 or not all(parts):
            raise ValueError("invalid published release metadata")
        if latest_metadata is None or parts[0] > latest_metadata[0]:
            latest_metadata = parts
    if latest_metadata is None:
        raise ValueError("no published upstream release")
    tag = latest_metadata[1]
    if tag.startswith("-") or any(ch in tag for ch in "\r\n "):
        raise ValueError("invalid upstream release tag")
    ref = f"refs/tags/{tag}"
    peeled = ref + "^{}"
    advertised = command(["git", "ls-remote", "https://github.com/ggml-org/llama.cpp.git", ref, peeled],
                         capture_stdout=True)
    refs = {}
    for line in advertised.splitlines():
        oid, name = line.split()
        refs[name] = validate_sha(oid)
    if ref not in refs and peeled not in refs:
        raise ValueError("published release tag has no immutable Git target")
    return refs.get(peeled) or refs[ref]


def release_for_commit(upstream):
    """Find a published release whose Git tag peels to this exact qualified SHA."""
    validate_sha(upstream)
    advertised = command(["git", "ls-remote", "--tags", "https://github.com/ggml-org/llama.cpp.git"],
                         capture_stdout=True, timeout=600, limit=8 * 1024 * 1024)
    refs = {}
    for line in advertised.splitlines():
        oid, name = line.split()
        refs[name] = validate_sha(oid)
    matching = {name.removeprefix("refs/tags/") for name, oid in refs.items()
                if name.startswith("refs/tags/") and not name.endswith("^{}")
                and (refs.get(name + "^{}") or oid) == upstream}
    if not matching:
        return None
    tags = sorted(matching)
    fields = " ".join(f"release{index}: release(tagName: {json.dumps(tag)}) "
                      "{ tagName isDraft publishedAt }" for index, tag in enumerate(tags))
    query = 'query { repository(owner: "ggml-org", name: "llama.cpp") { ' + fields + ' } }'
    result = json.loads(gh("api", "graphql", "-f", "query=" + query))
    if result.get("errors"):
        raise ValueError("could not verify published upstream release metadata")
    found = []
    for index, tag in enumerate(tags):
        release = result["data"]["repository"][f"release{index}"]
        if release is None:
            continue
        if release["tagName"] != tag:
            raise ValueError("published release tag differs from requested identity")
        if release["isDraft"] is False and release["publishedAt"]:
            found.append((release["publishedAt"], tag))
    return max(found)[1] if found else None
