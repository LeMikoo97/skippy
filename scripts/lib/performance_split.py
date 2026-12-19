"""Run a two-node split formation step with peer rendezvous and leader/worker lockstep."""

import ipaddress
import json
import os
import shutil
import subprocess
import sys
import time
from pathlib import Path

from .ci_artifacts import read_json
from .ci_process import command, start, stop
from .host_resources import HostResourceMonitor, format_resource_line
from .inference_admission import split_admissions_digest
from .inference_checks import ENDPOINT, memory_figures, offload
from .inference_peer import PeerControl, port_available
from .performance_arms import may_reject, split_server_args
from .performance_load import request_rate, run_point
from .process_memory import MemoryMonitor


def split_role():
    role = os.environ.get("JIANYANG_ROLE")
    if role not in {"leader", "worker"}:
        raise ValueError(f"split performance requires JIANYANG_ROLE=leader|worker, got {role!r}")
    return role


def split_peers():
    peers = json.loads(os.environ["JIANYANG_PEERS"])
    if (len(peers) != 2 or {peer["role"] for peer in peers} != {"leader", "worker"}
            or peers[0]["node"] == peers[1]["node"]):
        raise ValueError("split performance requires two distinct reserved machines (leader and worker)")
    by_role = {peer["role"]: peer for peer in peers}
    return by_role["leader"], by_role["worker"]


def _endpoint(host, port):
    address = ipaddress.ip_address(host)
    return f"[{address}]:{port}" if address.version == 6 else f"{address}:{port}"


def prepare_split_plan(binary, model, coordinate, context, plan_dir, worker, lanes=1):
    """Run `skippy plan-split` for the reserved pair and verify its admission manifest."""
    leader, follower = split_peers()
    shutil.rmtree(plan_dir, ignore_errors=True)
    plan_dir.parent.mkdir(parents=True, exist_ok=True)
    command([
        str(binary), "plan-split", "--model-path", str(model), "--model-id", coordinate,
        "--worker", _endpoint(leader["host"], 9400), "--worker", _endpoint(follower["host"], 9401),
        "--ctx-size", str(context), "--lanes", str(lanes), "--n-gpu-layers", "999",
        "--output-dir", str(plan_dir),
    ], timeout=900)
    admissions_sha256 = split_admissions_digest(read_json(plan_dir / "admissions.json"))
    return plan_dir / ("stage-1.json" if worker else "stage-0.json"), admissions_sha256


def split_segments(points):
    """Group consecutive points between `restart_before` boundaries so leader and worker restart together."""
    segments = []
    for point in points:
        if not segments or point.get("restart_before"):
            segments.append([point])
        else:
            segments[-1].append(point)
    return segments


def measure_split(built, help_text, model, inputs, key, index, server, shape, output, *,
                  work, harness_sha, ready_fn, traced_fn=None, trace=None, prefixes=("CUDA",), backend="cuda"):
    """Execute one split (arm, server, round) step in lockstep across leader and worker."""
    role = split_role()
    worker = role == "worker"
    coordinate = f'{inputs["repo"]}@{inputs["revision"]}'
    from .performance_plan import model_context, request_tokens
    context = model_context(shape, server, inputs["trained_context"])
    beyond = [point["id"] for point in server["points"]
              if "dataset" not in point and request_tokens(point) > context]
    if beyond:
        raise ValueError(f'{key} was trained on {context} tokens, fewer than {", ".join(beyond)} sends')
    pass_name = "trace" if index is None else f"r{index + 1}"
    name = f'{key}-{pass_name}-{built["label"]}-{server["id"]}'
    kv_cache_dir = (work / "kv-cache" / name).resolve()
    shutil.rmtree(kv_cache_dir, ignore_errors=True)
    kv_cache_dir.mkdir(parents=True, exist_ok=True)
    samples = []
    segments = split_segments(server["points"])
    restart_stop_s = None
    try:
        for seg_index, segment in enumerate(segments):
            step_id = f"{name}-s{seg_index}"
            log = output / f"{step_id}-{role}.log"
            plan_dir = work / "split" / step_id
            with PeerControl.from_environment(harness_sha, key, step_id) as peer:
                peer.phase = "preparing"
                stage_path, admissions_sha256 = prepare_split_plan(
                    built["binary"], model, coordinate, context, plan_dir, worker, lanes=server["lanes"])
                args, applied, missing = split_server_args(
                    built, help_text, stage_path, server, worker=worker, kv_cache_dir=kv_cache_dir)
                overrides = None
                if not worker and trace is not None and traced_fn is not None:
                    seg_trace = trace.parent / f"{trace.name}-s{seg_index}" if seg_index else trace
                    overrides = traced_fn(built, help_text, args, applied, missing, seg_trace)
                overrides = {**(overrides or {}), "SKIPPY_KV_CACHE_DISK_DIR": str(kv_cache_dir)}
                with log.open("wb") as stream:
                    if worker:
                        peer.await_peer(None)
                        port_available(peer.host, 9401)
                        process = start(args, overrides, stdin=subprocess.DEVNULL, stdout=stream, stderr=stream)
                        try:
                            peer.worker_ready(process, read_json(stage_path))
                            peer.await_peer("complete", process, seconds=18000)
                            if getattr(peer, "peer_phase", None) == "aborted":
                                peer.acknowledge()
                                return samples
                            offload(log, prefixes)
                            peer.acknowledge()
                            peer.save(output)
                        finally:
                            stop(process)
                        continue
                    peer.await_peer("ready")
                    port_available("127.0.0.1", 9337)
                    process = start(args, overrides, stdin=subprocess.DEVNULL, stdout=stream, stderr=stream)
                    segment_error = None
                    try:
                        opening = time.monotonic()
                        ready_fn(process, 900)
                        restart = None
                        if seg_index > 0 and restart_stop_s is not None:
                            # The previous segment's leader stopped and came back for this one.
                            restart = {"stop_s": round(restart_stop_s, 3),
                                       "ready_s": round(time.monotonic() - opening, 3)}
                            restart_stop_s = None
                        offload(log, prefixes)
                        memory = memory_figures(log, prefixes)
                        for point_index, point in enumerate(segment):
                            warmup = point.get("warmup_requests", shape["warmup_requests"])
                            server_pid = getattr(process, "pid", None)
                            with (
                                MemoryMonitor(server_pid) as monitor,
                                HostResourceMonitor(own_pids=[os.getpid(), server_pid]) as res_monitor,
                            ):
                                metrics, rejected = run_point(
                                    ENDPOINT, point, coordinate, inputs["tokenizer_path"], warmup,
                                    work / "aiperf" / name / point["id"],
                                    may_reject=may_reject(built, server, point), server_log=log,
                                    rate=request_rate(point, backend), context=context)
                            if rejected is not None and process.poll() is not None:
                                raise RuntimeError("server exited while it was rejecting requests; inspect its log")
                            process_memory = monitor.summary()
                            sample_memory = ({**memory, "process": process_memory}
                                             if process_memory is not None else dict(memory))
                            host_res = res_monitor.summary()
                            if host_res is not None:
                                print(format_resource_line(f'{name}/{point["id"]}', host_res),
                                      file=sys.stderr, flush=True)
                            sample = {
                                "model": key, "round": None if index is None else index + 1,
                                "arm": built["label"], "server": server["id"], "point": point["id"],
                                "applied": applied, "unsupported": missing, "metrics": metrics,
                                "rejected": rejected, "memory": sample_memory,
                                "restart": restart if point_index == 0 else None,
                                "split_admissions_sha256": admissions_sha256,
                            }
                            if host_res is not None:
                                sample["host_resources"] = host_res
                            samples.append(sample)
                    except Exception as error:
                        segment_error = error
                    finally:
                        # Release the worker cleanly on a diagnostic trace failure even if the leader exited.
                        if segment_error is None or index is None:
                            try:
                                if segment_error is None:
                                    peer.complete(process)
                                    peer.save(output)
                                else:
                                    peer.complete(None, phase="aborted")
                            except Exception:
                                if segment_error is None:
                                    stop(process)
                                    raise
                        if not worker and segment_error is None and seg_index + 1 < len(segments):
                            stopped = time.monotonic()
                            stop(process)
                            restart_stop_s = time.monotonic() - stopped
                        else:
                            stop(process)
                    if segment_error is not None:
                        raise segment_error
    finally:
        shutil.rmtree(kv_cache_dir, ignore_errors=True)
    return samples
