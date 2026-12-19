"""Offline contracts for nightly noise bands and regression confirmation."""

from decimal import Decimal
import unittest
from unittest.mock import patch

from lib import inference_noise_band as noise
from lib.inference_baselines import DIRECTION, TOLERANCE, apply_baselines, classify
from lib.inference_markdown import run_summary


CONTRACT = "c" * 64
WORKLOAD = "DGX Spark warm probe v2"


def night(number, value, *, contract=CONTRACT, outcome="passed", metric="prefill_tok_s", attempt=1):
    return {
        "id": f"{number}-{attempt}", "profile": "nightly", "source_sha": f"{number:040x}",
        "started_at": f"2026-11-{number:02d}T14:00:00Z", "outcome": "passed", "published": True,
        "configurations": [{"id": "example", "workload": WORKLOAD, "outcome": outcome, "metrics": [
            {"workload": WORKLOAD, "metric": metric, "contract_sha256": contract,
             "measured": None if outcome != "passed" else value},
        ]}],
    }


def baseline(value, metric="prefill_tok_s"):
    return [{"configuration": "example", "workload": WORKLOAD, "metric": metric,
             "contract_sha256": CONTRACT, "value": value, "source_sha": "a" * 40}]


def history(*values):
    """Newest-first published runs from chronological values."""
    return [night(number, value) for number, value in enumerate(values, start=1)][::-1]


def row(run):
    return run["configurations"][0]["metrics"][0]


class NoiseBandTests(unittest.TestCase):
    def test_default_classification_keeps_the_flat_tolerance(self):
        self.assertEqual(classify("decode_tok_s", 95, 100), "passed")
        self.assertEqual(classify("decode_tok_s", 94.99, 100), "regressed")
        self.assertEqual(classify("ttft_p95_ms", 94, 100), "improved")

    def test_band_separates_noise_from_regressions_and_missing_history(self):
        self.assertEqual(classify("decode_tok_s", 96, 100, 0.10), "passed")
        self.assertEqual(classify("decode_tok_s", 92, 100, 0.10), "noise")
        self.assertEqual(classify("ttft_p95_ms", 109, 100, 0.10), "noise")
        self.assertEqual(classify("decode_tok_s", 110, 100, 0.10), "noise")
        self.assertEqual(classify("decode_tok_s", 89, 100, 0.10), "regressed")
        self.assertEqual(classify("ttft_p95_ms", 111, 100, 0.10), "regressed")
        self.assertEqual(classify("decode_tok_s", 111, 100, 0.10), "improved")
        self.assertEqual(classify("decode_tok_s", 80, 100, None), "inconclusive")
        self.assertEqual(classify("decode_tok_s", 120, 100, None), "improved")

    def test_changes_use_consecutive_comparable_measurements_within_the_window(self):
        runs = history(100, 110, 99)
        runs[0]["configurations"][0]["metrics"][0]["contract_sha256"] = "d" * 64
        runs.insert(1, night(9, None, outcome="failed"))
        runs.insert(0, night(10, 108.9, contract="d" * 64))
        changes = noise.nightly_changes(runs, DIRECTION)
        self.assertEqual(changes[("example", WORKLOAD, "prefill_tok_s")], [Decimal("0.1"), Decimal("0.1")])
        with patch.object(noise, "NOISE_RUNS", 2):
            self.assertEqual(noise.nightly_changes(runs, DIRECTION)[("example", WORKLOAD, "prefill_tok_s")],
                             [Decimal("0.1")])

    def test_band_is_k_robust_spreads_with_the_tolerance_as_floor(self):
        changes = [Decimal(value) for value in ("0.02", "-0.04", "0.06", "-0.10")]
        band = noise.noise_band(changes, TOLERANCE)
        spread = Decimal("1.4826") * Decimal("0.05")
        self.assertEqual(band, {"band": float(3 * spread), "spread": float(spread), "changes": 4})
        quiet = noise.noise_band([Decimal("0.001")] * 4, TOLERANCE)
        self.assertEqual(quiet["band"], 0.05)
        self.assertEqual(noise.noise_band(changes[:3], TOLERANCE), {"band": None, "changes": 3})

    def test_noise_does_not_fail_or_promote_but_is_labelled(self):
        published = history(100, 108, 100, 92, 100)
        result, saved = apply_baselines(night(6, 91), baseline(100), published)
        measured = row(result)
        self.assertEqual(measured["verdict"], "noise")
        self.assertEqual(result["outcome"], "passed")
        self.assertEqual(saved[0]["value"], 100)
        self.assertEqual(saved[0]["latest_passing"]["value"], 91)
        self.assertGreater(measured["noise_band"]["band"], 0.09)
        improved, kept = apply_baselines(night(6, 109), baseline(100), published)
        self.assertEqual(row(improved)["verdict"], "noise")
        self.assertNotIn("baseline_update", row(improved))
        self.assertEqual(kept[0]["value"], 100)
        summary = run_summary({"schema_version": 1, "runs": [result]}, result["id"])
        self.assertIn("| Noise band | Comparison |", summary)
        self.assertIn(f'| -9.00% | ±{measured["noise_band"]["band"] * 100:.2f}% from 4 changes | Within noise |',
                      summary)

    def test_regression_beyond_the_band_fails_only_once_confirmed(self):
        published = history(100, 101, 100, 101, 100)
        first, saved = apply_baselines(night(6, 90), baseline(100), published)
        self.assertEqual(row(first)["verdict"], "unconfirmed")
        self.assertEqual(first["outcome"], "passed")
        self.assertEqual(saved[0]["value"], 100)
        self.assertNotIn("latest_passing", saved[0])
        confirmed, kept = apply_baselines(night(7, 91), saved, [first, *published])
        self.assertEqual(row(confirmed)["verdict"], "regressed")
        self.assertEqual(confirmed["outcome"], "failed")
        self.assertEqual(kept[0]["value"], 100)
        summary = run_summary({"schema_version": 1, "runs": [first]}, first["id"])
        self.assertIn("| ±5.00% from 4 changes | Unconfirmed regression |", summary)
        with patch.object(noise, "CONFIRM", False):
            unconfirmed, _ = apply_baselines(night(6, 90), baseline(100), published)
            self.assertEqual(unconfirmed["outcome"], "failed")

    def test_confirmation_requires_the_same_workload_fingerprint(self):
        published = history(100, 101, 100, 101, 100, 90)
        published[0]["configurations"][0]["metrics"][0]["contract_sha256"] = "d" * 64
        result, _ = apply_baselines(night(6, 90), baseline(100), published)
        self.assertEqual(row(result)["verdict"], "unconfirmed")

    def test_an_earlier_attempt_of_the_same_run_does_not_confirm_a_regression(self):
        published = history(*[100] * 14)
        first, saved = apply_baselines(night(15, 80), baseline(100), published)
        self.assertEqual(row(first)["verdict"], "unconfirmed")
        retry, _ = apply_baselines(night(15, 80, attempt=2), saved, [first, *published])
        self.assertEqual(row(retry)["verdict"], "unconfirmed")
        self.assertEqual(retry["outcome"], "passed")
        self.assertEqual(row(retry)["noise_band"]["changes"], 13)
        confirmed, _ = apply_baselines(night(16, 80), saved, [retry, first, *published])
        self.assertEqual(row(confirmed)["verdict"], "regressed")
        self.assertEqual(confirmed["outcome"], "failed")

    def test_the_noise_window_holds_the_latest_attempt_of_each_earlier_run(self):
        published = history(100, 101, 100, 101, 100)
        retried = [night(6, 80, attempt=2), night(6, 60), *published]
        self.assertEqual([run["id"] for run in noise.earlier_runs(retried, "7-1")],
                         ["6-2", "5-1", "4-1", "3-1", "2-1", "1-1"])
        self.assertEqual([run["id"] for run in noise.earlier_runs(retried, "6-3")],
                         ["5-1", "4-1", "3-1", "2-1", "1-1"])
        duplicated = [night(5, 100, attempt=attempt) for attempt in (4, 3, 2)] + published
        result, _ = apply_baselines(night(6, 100), baseline(100), duplicated)
        self.assertEqual(row(result)["noise_band"]["changes"], 4)

    def test_too_little_history_reports_without_failing(self):
        result, saved = apply_baselines(night(3, 80), baseline(100), history(100, 100))
        self.assertEqual(row(result)["verdict"], "inconclusive")
        self.assertEqual(row(result)["noise_band"], {"band": None, "changes": 1})
        self.assertEqual(result["outcome"], "passed")
        self.assertEqual(saved[0]["value"], 100)
        summary = run_summary({"schema_version": 1, "runs": [result]}, result["id"])
        self.assertIn("| -20.00% | Too little history (1 change) | Inconclusive |", summary)

    def test_lab_failures_still_fail_whatever_the_performance_verdict(self):
        failed = {**night(6, 100), "outcome": "failed"}
        failed["configurations"].append({"id": "broken", "workload": WORKLOAD, "outcome": "failed",
                                         "metrics": [{"workload": WORKLOAD, "metric": "prefill_tok_s",
                                                      "measured": None}]})
        result, _ = apply_baselines(failed, baseline(100), history(100, 101, 100, 101, 100))
        self.assertEqual(row(result)["verdict"], "passed")
        self.assertEqual(result["outcome"], "failed")

    def test_without_history_the_existing_comparison_is_unchanged(self):
        result, _ = apply_baselines(night(6, 94), baseline(100))
        self.assertEqual(row(result)["verdict"], "regressed")
        self.assertNotIn("noise_band", row(result))
        self.assertEqual(result["outcome"], "failed")


if __name__ == "__main__":
    unittest.main()
