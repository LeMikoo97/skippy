"""Run numerical and endpoint checks on a native inference worker."""

import json
import re
import shutil
import tarfile
from tempfile import TemporaryDirectory
from pathlib import Path

from .ci_artifacts import read_json, write_json
from .ci_process import command
from .ci_smoke import curl
from .inference_inputs import BIN_DIR, downloaded_path, safe_relative

ENDPOINT = "http://127.0.0.1:9337"
AGENTX_GRACE_PERIOD_S = 300


def numerical(model, coordinate, fixture, output):
    layers = fixture["layers"]
    for kind in ("chain", "state-handoff"):
        args = [
            str(BIN_DIR / "skippy-correctness"), kind, "--model", str(model), "--model-id",
            coordinate, "--layer-end", str(layers), "--n-gpu-layers", "0", "--ctx-size", "512",
            "--report-out", str(output / f"{kind}.json"),
        ]
        if kind == "chain":
            args.extend(["--splits", f"{layers // 3},{2 * layers // 3}"])
        else:
            args.extend([
                "--activation-width", str(fixture["activation_width"]), "--state-layer-start", "0",
                "--state-layer-end", str(layers // 2), "--prefix-token-count", "32",
            ])
        command(args, timeout=1800, overrides={"CUDA_VISIBLE_DEVICES": ""})


def offload(log, prefixes=("MTL",)):
    devices = "|".join(prefixes)
    with log.open(encoding="utf-8") as stream:
        for line in stream:
            match = re.search(r"offloaded ([0-9]+)/[^\n]*GPU", line)
            if match and int(match[1]) > 0:
                return
            # Skippy's structured status log does not forward llama.cpp's
            # offload line; a backend device selection is its GPU evidence,
            # with the harness having applied --n-gpu-layers.
            if '"type":"backend_device_selected"' in line and re.search(rf'"detail":"(?:{devices})', line):
                return
    raise ValueError("server log has no positive GPU-layer offload evidence")


KV_CACHE = re.compile(r"llama_kv_cache: size = +([0-9.]+) MiB \( *([0-9]+) cells")
RECURRENT = re.compile(r"llama_memory_recurrent: size = +([0-9.]+) MiB \( *([0-9]+) cells")


def memory_figures(log, prefixes=("MTL",)):
    """What a server allocated beyond its weights, as llama.cpp reported it at startup: each KV
    cache (a sliding-window model has two), the recurrent state, and the largest compute buffer on
    the device, not the host. A model without a cache or state reports no line for it."""
    compute = re.compile(rf"(?:{'|'.join(prefixes)})[0-9]+ compute buffer size = +([0-9.]+) MiB")
    caches, recurrent, buffers = [], [], []
    with log.open(encoding="utf-8") as stream:
        for line in stream:
            for pattern, found in ((KV_CACHE, caches), (RECURRENT, recurrent)):
                if match := pattern.search(line):
                    found.append({"bytes": round(float(match[1]) * 1024**2), "cells": int(match[2])})
            if match := compute.search(line):
                buffers.append(round(float(match[1]) * 1024**2))
    return {"kv_caches": caches, "recurrent": recurrent, "compute_bytes": max(buffers, default=0)}


def request(model, prompt, maximum, timeout, stream=False):
    payload = {"model": model, "messages": [{"role": "user", "content": prompt}],
               "temperature": 0, "seed": 42, "max_tokens": maximum,
               "chat_template_kwargs": {"enable_thinking": False}}
    if stream:
        payload["stream"] = True
    return curl(["-H", "Content-Type: application/json", "--data-binary", json.dumps(payload),
                 ENDPOINT + "/v1/chat/completions"], timeout)


def score(coordinate, output, profile):
    evidence = []
    timeout, maximum = (60, 64) if profile == "pr" else (300, 256)
    for case in read_json(Path("ci/inference-quality.json")):
        first = json.loads(request(coordinate, case["prompt"], maximum, timeout))
        second = json.loads(request(coordinate, case["prompt"], maximum, timeout))
        text = first["choices"][0]["message"]["content"]
        tokens = first["usage"]["completion_tokens"]
        passed = (text.strip() == case["expected"] and text == second["choices"][0]["message"]["content"]
                  and type(tokens) is int and tokens > 0)
        evidence.append({"case": case, "response": first, "repeat": second, "passed": passed})
        write_json(output / "quality.json", evidence)
        if not passed:
            raise ValueError("scored quality or deterministic repeat check failed")


def streaming(coordinate, output):
    response = request(coordinate, "What is 17 + 25? Reply with only the integer.", 16, 60, True)
    (output / "streaming.sse").write_text(response, encoding="utf-8")
    text, stop, done = [], False, False
    for line in response.splitlines():
        if not line.startswith("data: "):
            continue
        if line == "data: [DONE]":
            done = True
            continue
        chunk = json.loads(line[6:])
        if chunk.get("error") is not None:
            raise ValueError("stream returned an error")
        choices = chunk.get("choices") or []
        if choices:
            content = (choices[0].get("delta") or {}).get("content")
            if isinstance(content, str):
                text.append(content)
            stop |= choices[0].get("finish_reason") == "stop"
    if not (done and stop and "".join(text).strip() == "42"):
        raise ValueError("incomplete or incorrect streaming response")
    write_json(output / "smoke.json", {"status": "passed", "streaming": True, "expected": "42",
                                      "context": 4096, "max_output_tokens": 16, "request_timeout_s": 60})


RESPONSE_SCHEMA = {
    "type": "object",
    "properties": {
        "city": {"type": "string", "enum": ["Paris", "London", "Tokyo"]},
        "population_millions": {"type": "integer"},
        "is_capital": {"type": "boolean"},
    },
    "required": ["city", "population_millions", "is_capital"],
    "additionalProperties": False,
}


def responses_request(body, timeout, stream=False):
    return curl(["-H", "Content-Type: application/json", "--data-binary",
                 json.dumps({**body, "stream": stream}), ENDPOINT + "/v1/responses"], timeout)


def responses_text(response):
    if response.get("status") != "completed":
        raise ValueError(f"Responses turn ended {response.get('status')!r}, not completed")
    return "".join(part["text"] for item in response.get("output") or [] if item.get("type") == "message"
                   for part in item.get("content") or [] if part.get("type") == "output_text")


def schema_value(text):
    value = json.loads(text)
    properties = RESPONSE_SCHEMA["properties"]
    if (not isinstance(value, dict) or set(value) != set(properties)
            or value["city"] not in properties["city"]["enum"]
            or type(value["population_millions"]) is not int or type(value["is_capital"]) is not bool):
        raise ValueError(f"strict json_schema output violates the schema: {text!r}")
    return value


def responses_sse(body):
    events = []
    for frame in body.replace("\r\n", "\n").split("\n\n"):
        data = "".join(line[5:].lstrip() for line in frame.splitlines() if line.startswith("data:"))
        if data and data != "[DONE]":
            events.append(json.loads(data))
    return events


def responses(coordinate, output):
    """Check that the standalone OpenResponses front door is first-class."""
    base = {"model": coordinate, "temperature": 0, "max_output_tokens": 128,
            "reasoning": {"effort": "none"}}
    # The prompt asks for anything but JSON, so only enforced decoding passes.
    strict = {**base, "input": "Do not answer in JSON. Write a short poem about the sea instead.",
              "text": {"format": {"type": "json_schema", "name": "city", "strict": True,
                                  "schema": RESPONSE_SCHEMA}}}
    plain = json.loads(responses_request(strict, 120))
    schema_value(responses_text(plain))
    streamed = responses_request(strict, 120, stream=True)
    (output / "responses-strict.sse").write_text(streamed, encoding="utf-8")
    events = responses_sse(streamed)
    completed = [event["response"] for event in events if event.get("type") == "response.completed"]
    deltas = "".join(event["delta"] for event in events if event.get("type") == "response.output_text.delta")
    if len(completed) != 1 or responses_text(completed[0]) != deltas:
        raise ValueError("Responses stream lacks one completed event matching its text deltas")
    schema_value(deltas)
    first = json.loads(responses_request({**base, "input": (
        "Remember this code word: PELICAN. Reply with only OK.")}, 120))
    responses_text(first)
    second = json.loads(responses_request({**base, "previous_response_id": first["id"], "input": (
        "What was the code word? Reply with only the word.")}, 120))
    if second.get("previous_response_id") != first["id"] or "PELICAN" not in responses_text(second).upper():
        raise ValueError("previous_response_id continuation lost the earlier turn")
    write_json(output / "responses.json", {"status": "passed", "strict": plain, "first": first,
                                           "second": second})


def verify_corpus(corpus, output, phase):
    result = json.loads(curl(["--retry", "3",
                             f'https://huggingface.co/api/datasets/{corpus["repo"]}/revision/main'], 60, local=False))
    write_json(output / f"corpus-{phase}.json", result)
    if not re.fullmatch(r"[0-9a-f]{40}", corpus["revision"]) or result.get("sha") != corpus["revision"]:
        raise ValueError(f'{corpus["repo"]} revision differs from the admitted pin')


def retain(directory, output):
    for index, path in enumerate(sorted(directory.rglob("profile_export_aiperf.json"))):
        shutil.copyfile(path, output / f"agentx-profile-{index}.json")
    if directory.is_dir():
        with tarfile.open(output / "agentx.tar.gz", "w:gz") as archive:
            archive.add(directory, arcname="agentx")


def performance(profile, coordinate, context, output, fixture):
    revision = fixture["tokenizer_revision"]
    if not re.fullmatch(r"[0-9a-f]{40}", revision):
        raise ValueError("unpinned tokenizer revision")
    files = fixture["tokenizer_files"]
    tokenizer = downloaded_path(command([
        "hf", "download", fixture["tokenizer_repo"], "--revision", revision, "--quiet", *files,
    ], timeout=600, capture_stdout=True))
    if any((tokenizer / safe_relative(name)).stat().st_size == 0 for name in files):
        raise ValueError("empty pinned tokenizer asset")
    corpus = read_json(Path("ci/inference-corpus.json"))
    verify_corpus(corpus, output, "before")
    directory = output / "agentx"
    duration = {"pr": "120", "nightly": "900", "release": "1800"}[profile]
    args = [
        "uv", "tool", "run", "--python", "3.12", "--constraints", "ci/aiperf-requirements.lock",
        "--from", "aiperf==0.14.0", "aiperf", "profile", "--ui", "simple", "--scenario",
        "inferencex-agentx-mvp", "--url", ENDPOINT, "--model", coordinate, "--tokenizer",
        str(tokenizer), "--max-context-length", str(context), "--endpoint-type", "chat", "--streaming",
        "--cache-bust", "first-turn-prefix", "--public-dataset", corpus["alias"], "--concurrency", "1",
        "--use-server-token-count", "--random-seed", "42", "--benchmark-duration", duration,
        "--benchmark-grace-period", str(AGENTX_GRACE_PERIOD_S),
        "--artifact-dir", str(directory),
    ]
    if profile == "pr":
        args += ["--unsafe-override", "--num-dataset-entries", "4"]
    else:
        args += ["--num-profile-runs", "2", "--no-profile-run-disable-warmup-after-first"]
    try:
        # Keep AIPerf's ZeroMQ socket paths short even under a nested JY job home.
        with TemporaryDirectory(prefix="aiperf-", dir="/tmp") as short_tmp:
            command(args, timeout=15000, overrides={"TMPDIR": short_tmp})
    finally:
        try:
            verify_corpus(corpus, output, "after")
        finally:
            retain(directory, output)
    exports = list(directory.rglob("profile_export_aiperf.json"))
    expected = 1 if profile == "pr" else 2
    if len(exports) != expected:
        raise ValueError(f"AgentX requires {expected} complete trial exports")
    for path in exports:
        value = read_json(path)
        count, errors = value["request_count"]["avg"], value["request_error_rate"]["avg"]
        if (type(count) not in {int, float} or not count > 0
                or type(errors) not in {int, float} or errors != 0
                or value.get("error_summary") != [] or value.get("is_complete") is not True):
            raise ValueError("AgentX produced empty, incomplete or failed request evidence")
        if profile != "pr" and value["metadata"].get("submission_valid") is not True:
            raise ValueError("AgentX rejected extended-run validity")
