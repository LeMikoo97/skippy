"""Contract tests for publishing nightly controlled performance evidence to Hugging Face."""

from pathlib import Path
from runpy import run_path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
import unittest
from unittest.mock import patch

from lib.ci_artifacts import read_json, write_json
from lib.inference_baselines import apply_baselines
from lib.inference_markdown import dataset_card
from lib.performance_nightly import lane_report, night
from lib.performance_publish import PROFILE, nightly_performance_run

CANDIDATE = "a" * 40
BASELINE = "b" * 40
PUBLISHER = Path(__file__).resolve().parents[1] / "inference-performance-publish.py"
LANE = {"id": "metal-mini", "backend": "metal", "node": "macmini-1", "model": "qwen35-4b", "rounds": 3,
        "servers": ["lanes1"], "trace": False}


def write_lane_evidence(root, lane, *, tok_s=100.0, ttft=200.0, itl=10.0, base_tok_s=100.0, run_id="11",
                        applied=None):
    directory = root / f'inference-performance-{lane["id"]}-{run_id}-1'
    directory.mkdir(parents=True)
    plan = {
        "harness": "c" * 40,
        "backend": lane["backend"],
        "models": [lane["model"]],
        "rounds": lane["rounds"],
        "servers": lane["servers"],
        "trace": False,
        "arms": [
            {"label": "candidate", "kind": "skippy", "sha": CANDIDATE},
            {"label": "baseline", "kind": "skippy", "sha": BASELINE},
        ],
        "jobs": [{"label": lane["node"], "node": lane["node"], "spec": {}}],
    }
    samples = []
    for round_index in range(1, lane["rounds"] + 1):
        for arm, rate in (("candidate", tok_s), ("baseline", base_tok_s)):
            samples.append({
                "model": lane["model"],
                "server": "lanes1",
                "point": "single-short",
                "round": round_index,
                "arm": arm,
                "applied": applied or {"batch_policy": "prompt_order"},
                "unsupported": [],
                "rejected": None,
                "metrics": {
                    "output_tok_s": rate + round_index * 0.1,
                    "request_per_s": 1.0,
                    "ttft_ms_p50": ttft,
                    "ttft_ms_p95": ttft * 1.1,
                    "itl_ms_p50": itl,
                    "latency_ms_p50": 1000.0,
                    "output_tokens_mean": 128.0,
                },
            })
    record = {
        "harness": "c" * 40,
        "started_at": "2026-12-07T11:07:00Z",
        "host": {"node": lane["node"], "backend": lane["backend"], "chip": "Apple M5 Pro"},
        "arms": [
            {"label": "candidate", "kind": "skippy", "sha": CANDIDATE, "binary_sha256": "1" * 64},
            {"label": "baseline", "kind": "skippy", "sha": BASELINE, "binary_sha256": "2" * 64},
        ],
        "rounds": lane["rounds"],
        "models": {
            lane["model"]: {"repo": "unsloth/Qwen3.5-4B-GGUF", "revision": "d" * 40, "files": [],
                            "trained_context": 262144},
        },
        "samples": samples,
    }
    write_json(directory / "plan.json", plan)
    write_json(directory / "jobs.json", [{"id": "job_1"}])
    write_json(directory / f'{lane["node"]}-performance.json', record)
    return directory


class PerformancePublishTests(unittest.TestCase):
    def test_admit_requires_protected_main_performance_nightly_workflow(self):
        admit = run_path(str(PUBLISHER))["admit"]
        env = {
            "GITHUB_REPOSITORY": "Mesh-LLM/skippy",
            "GITHUB_REF": "refs/heads/main",
            "GITHUB_WORKFLOW_REF": "Mesh-LLM/skippy/.github/workflows/inference-performance-nightly.yml@refs/heads/main",
            "GITHUB_EVENT_NAME": "schedule",
            "GITHUB_SHA": CANDIDATE,
            "GITHUB_WORKFLOW_SHA": CANDIDATE,
            "CANDIDATE": CANDIDATE,
            "GITHUB_RUN_ID": "42",
            "GITHUB_RUN_ATTEMPT": "1",
            "GITHUB_RUN_NUMBER": "7",
            "RUN_STARTED_AT": "2026-12-07T11:07:00Z",
            "REPORT_RESULT": "success",
        }
        self.assertEqual(admit(env), (CANDIDATE, "42", "1", 7, "2026-12-07T11:07:00Z", True))
        for override in (
            {"GITHUB_WORKFLOW_REF": "Mesh-LLM/skippy/.github/workflows/inference.yml@refs/heads/main"},
            {"GITHUB_REF": "refs/heads/feature"},
            {"CANDIDATE": BASELINE},
            {"GITHUB_EVENT_NAME": "pull_request"},
        ):
            with self.assertRaises(ValueError):
                admit({**env, **override})

    def test_controlled_nightly_evidence_builds_card_and_tracks_baselines(self):
        with TemporaryDirectory() as tmp:
            root = Path(tmp)
            lane_dir = write_lane_evidence(root, LANE, tok_s=100.0, base_tok_s=100.0)
            result = night(CANDIDATE, BASELINE, "commits",
                           [lane_report(LANE, lane_dir, CANDIDATE, BASELINE, "commits")])
            (root / "nightly").mkdir()
            write_json(root / "nightly/nightly.json", result)

            run = nightly_performance_run(root, CANDIDATE, "11", "1", "2026-12-07T11:07:00Z", True)
            self.assertEqual(run["profile"], PROFILE)
            self.assertEqual(run["outcome"], "passed")
            self.assertEqual(len(run["configurations"]), 1)
            config = run["configurations"][0]
            self.assertEqual(config["id"], "metal-mini/qwen35-4b/lanes1/single-short")
            self.assertEqual([m["metric"] for m in config["metrics"]], ["output_tok_s", "ttft_ms_p50", "itl_ms_p50"])

            seeded, baselines = apply_baselines(run, [])
            self.assertEqual(seeded["outcome"], "passed")
            self.assertEqual(len(baselines), 3)

            card = dataset_card({"schema_version": 1, "runs": [seeded], "active_baselines": baselines})
            self.assertIn("### Controlled metal · macmini-1 · lanes1", card)
            self.assertIn("metal-mini · Qwen3.5-4B · single-short", card)
            self.assertIn("Values are candidate medians over interleaved rounds; latency uses round p50.", card)

    def test_failed_lane_is_marked_failed_and_excluded_from_baseline_promotion(self):
        with TemporaryDirectory() as tmp:
            root = Path(tmp)
            failed_lane = lane_report(LANE, None, CANDIDATE, BASELINE, "commits")
            result = night(CANDIDATE, BASELINE, "commits", [failed_lane])
            (root / "nightly").mkdir()
            write_json(root / "nightly/nightly.json", result)

            run = nightly_performance_run(root, CANDIDATE, "11", "1", "2026-12-07T11:07:00Z", True)
            self.assertEqual(run["outcome"], "failed")
            self.assertEqual(run["configurations"][0]["outcome"], "failed")
            evaluated, baselines = apply_baselines(run, [])
            self.assertEqual(evaluated["outcome"], "failed")
            self.assertEqual(baselines, [])

    def test_changed_applied_settings_produce_distinct_contract_fingerprint(self):
        with TemporaryDirectory() as tmp:
            root = Path(tmp)
            lane_dir = write_lane_evidence(root, LANE, applied={"batch_policy": "prompt_order"})
            result = night(CANDIDATE, BASELINE, "commits",
                           [lane_report(LANE, lane_dir, CANDIDATE, BASELINE, "commits")])
            (root / "nightly").mkdir()
            write_json(root / "nightly/nightly.json", result)
            first = nightly_performance_run(root, CANDIDATE, "11", "1", "2026-12-07T11:07:00Z", True)

            lane_dir = write_lane_evidence(root, LANE, run_id="12", applied={"batch_policy": "arrival_order"})
            result = night(CANDIDATE, BASELINE, "commits",
                           [lane_report(LANE, lane_dir, CANDIDATE, BASELINE, "commits")])
            write_json(root / "nightly/nightly.json", result)
            second = nightly_performance_run(root, CANDIDATE, "12", "1", "2026-12-08T11:07:00Z", True)

            self.assertNotEqual(
                first["configurations"][0]["metrics"][0]["contract_sha256"],
                second["configurations"][0]["metrics"][0]["contract_sha256"],
            )

    def test_cross_profile_transition_accepts_lower_workflow_run_number_with_newer_run_id(self):
        base_publisher = run_path(str(Path(__file__).resolve().parents[1] / "inference-publish-nightly.py"))
        with TemporaryDirectory() as tmp:
            root = Path(tmp)
            hub = root / "hub"
            hub.mkdir()
            old_run = {
                "id": "100-1", "profile": "nightly", "source_sha": BASELINE,
                "started_at": "2026-12-06T14:00:00Z", "outcome": "passed", "published": True,
                "configurations": [],
            }
            (hub / "runs/100").mkdir(parents=True)
            write_json(hub / "runs/100/1.parquet", old_run)
            write_json(hub / "baselines.json", {
                "schema_version": 1, "last_run_number": 120,
                "history": ["runs/100/1.parquet"], "baselines": [],
            })

            evidence = root / "evidence"
            lane_dir = write_lane_evidence(evidence, LANE, run_id="200")
            result = night(CANDIDATE, BASELINE, "commits",
                           [lane_report(LANE, lane_dir, CANDIDATE, BASELINE, "commits")])
            (evidence / "nightly").mkdir()
            write_json(evidence / "nightly/nightly.json", result)

            committed = {}

            class FakeApi:
                def dataset_info(self, repo, *, token):
                    return SimpleNamespace(
                        id=repo, private=False, gated=False, sha="e" * 40,
                        siblings=[SimpleNamespace(rfilename=p.relative_to(hub).as_posix())
                                  for p in hub.rglob("*") if p.is_file()],
                    )

                def create_commit(self, *, repo_id, repo_type, operations, parent_commit, commit_message):
                    for op in operations:
                        if op.get("path_or_fileobj") is not None:
                            committed[op["path_in_repo"]] = op["path_or_fileobj"].read_bytes()
                    return SimpleNamespace(commit_url="https://example.invalid/commit", oid="f" * 40)

            def fake_fetch(repo, path, *, repo_type, revision, token):
                return hub / path

            def fake_write_run(path, run):
                write_json(path, run)

            def fake_export(charts, output):
                output.mkdir(parents=True, exist_ok=True)
                for idx in range(1, len(charts) + 1):
                    p = output / f"charts/qualification-{idx}.png"
                    p.parent.mkdir(parents=True, exist_ok=True)
                    p.write_bytes(b"\x89PNG\r\n\x1a\n")

            with patch.dict(base_publisher["publish"].__globals__,
                            read_run=read_json, write_run=fake_write_run, export_charts=fake_export):
                published = base_publisher["publish"](
                    FakeApi(), fake_fetch,
                    lambda **kw: kw, lambda **kw: kw,
                    evidence, (CANDIDATE, "200", "1", 1, "2026-12-07T11:07:00Z", True),
                    run_builder=nightly_performance_run,
                    commit_prefix="Publish Skippy nightly inference performance",
                )
            self.assertEqual(published["profile"], PROFILE)
            self.assertEqual(published["id"], "200-1")
            self.assertIn("runs/200/1.parquet", committed)
            self.assertIn("README.md", committed)
            self.assertIn("baselines.json", committed)

    def test_pool_failover_machine_a_b_a_scopes_baselines_by_actual_host_without_clobbering(self):
        pool_lane = {
            "id": "metal-mini", "backend": "metal", "node": None,
            "nodes": ["macmini-a", "macmini-b"], "hardware": "Apple M5 Pro",
            "model": "qwen35-4b", "rounds": 3, "servers": ["lanes1"], "trace": False,
        }

        def publish_night(root, run_id, started_at, actual_node, tok_s, baselines, history):
            lane_stub = {**pool_lane, "node": actual_node}
            lane_dir = write_lane_evidence(root, lane_stub, tok_s=tok_s, base_tok_s=tok_s, run_id=run_id)
            result = night(CANDIDATE, BASELINE, "commits",
                           [lane_report(pool_lane, lane_dir, CANDIDATE, BASELINE, "commits")])
            self.assertEqual(result["lanes"][0]["ran_on"], actual_node)
            (root / "nightly").mkdir(exist_ok=True)
            write_json(root / "nightly/nightly.json", result)
            run = nightly_performance_run(root, CANDIDATE, run_id, "1", started_at, True)
            return apply_baselines(run, baselines, history)

        with TemporaryDirectory() as tmp:
            root = Path(tmp)
            # Night 1 on Machine A (100 tok/s) -> seeds Machine A baseline
            r1, b1 = publish_night(root, "101", "2026-12-07T11:07:00Z", "macmini-a", 100.0, [], [])
            self.assertEqual(r1["configurations"][0]["workload"], "Controlled metal · macmini-a · lanes1")
            self.assertEqual(len(b1), 3)

            # Night 2 fails over to Machine B (140 tok/s) -> seeds Machine B independently, Machine A untouched
            r2, b2 = publish_night(root, "102", "2026-12-08T11:07:00Z", "macmini-b", 140.0, b1, [r1])
            self.assertEqual(r2["configurations"][0]["workload"], "Controlled metal · macmini-b · lanes1")
            self.assertEqual(len(b2), 6)
            by_workload = {(item["workload"], item["metric"]): item for item in b2}
            self.assertAlmostEqual(by_workload[("Controlled metal · macmini-a · lanes1", "output_tok_s")]["value"], 100.2)
            self.assertAlmostEqual(by_workload[("Controlled metal · macmini-b · lanes1", "output_tok_s")]["value"], 140.2)
            self.assertNotEqual(
                by_workload[("Controlled metal · macmini-a · lanes1", "output_tok_s")]["contract_sha256"],
                by_workload[("Controlled metal · macmini-b · lanes1", "output_tok_s")]["contract_sha256"],
            )

            # Night 3 returns to Machine A (101 tok/s) -> compares directly against Machine A's untouched Night 1 baseline
            r3, b3 = publish_night(root, "103", "2026-12-09T11:07:00Z", "macmini-a", 101.0, b2, [r2, r1])
            tok_row = next(m for m in r3["configurations"][0]["metrics"] if m["metric"] == "output_tok_s")
            self.assertAlmostEqual(tok_row["reference"]["value"], 100.2)
            self.assertEqual(tok_row["verdict"], "passed")
            self.assertEqual(len(b3), 6)


if __name__ == "__main__":
    unittest.main()
