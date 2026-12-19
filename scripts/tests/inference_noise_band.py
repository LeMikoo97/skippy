"""Offline contracts for nightly noise bands and regression confirmation."""

from decimal import Decimal
import unittest
from unittest.mock import patch

from lib import inference_noise_band as noise
from lib.inference_baselines import DIRECTION, TOLERANCE, apply_baselines, classify
from lib.inference_markdown import run_summary


CONTRACT = "c" * 64
WORKLOAD = "DGX Spark warm probe v2"


def night(number, value, *, contract=CONTRACT, outcome="passed", metric="prefill_tok_s",
          attempt=1, profile="nightly", sha=None):
    return {
        "id": f"{number}-{attempt}", "profile": profile,
        "source_sha": sha or f"{number:040x}",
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
        self.assertEqual(classify("decode_tok_s", 120, 100, None), "inconclusive")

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
        improved, kept = apply_baselines(night(3, 120), baseline(100), history(100, 100))
        self.assertEqual(row(improved)["verdict"], "inconclusive")
        self.assertNotIn("baseline_update", row(improved))
        self.assertEqual(kept[0]["value"], 100)

    def test_alternating_profiles_keep_full_noise_window_and_confirmation(self):
        interleaved = []
        for idx in range(1, 15):
            interleaved.append(night(idx * 2 - 1, 100, profile="nightly"))
            interleaved.append(night(idx * 2, 100, profile="nightly-performance"))
        published = interleaved[::-1]
        self.assertEqual(len(noise.earlier_runs(published, "99-1", profile="nightly")), 14)
        first, saved = apply_baselines(night(29, 80, profile="nightly"), baseline(100), published)
        self.assertEqual(row(first)["verdict"], "unconfirmed")
        self.assertEqual(row(first)["noise_band"]["changes"], 13)
        other_profile = night(30, 100, profile="nightly-performance")
        confirmed, _ = apply_baselines(
            night(31, 80, profile="nightly"), saved, [other_profile, first, *published],
        )
        self.assertEqual(row(confirmed)["verdict"], "regressed")
        self.assertEqual(confirmed["outcome"], "failed")
        failed_night = night(32, None, outcome="failed", profile="nightly")
        unbridged, _ = apply_baselines(
            night(33, 80, profile="nightly"), saved, [failed_night, first, *published],
        )
        self.assertEqual(row(unbridged)["verdict"], "unconfirmed")

        # A failed parent lane (or empty-metrics failure) also blocks bridging across runs.
        cell_id = "metal-mini/qwen35-4b/lanes1/single-short"
        cell_hist = [
            {**night(n, 100, profile="nightly-performance"),
             "configurations": [{"id": cell_id, "workload": WORKLOAD, "outcome": "passed",
                                 "metrics": [{"workload": WORKLOAD, "metric": "prefill_tok_s",
                                              "contract_sha256": CONTRACT, "measured": 100}]}]}
            for n in range(1, 6)
        ][::-1]
        cell_base = [{"configuration": cell_id, "workload": WORKLOAD, "metric": "prefill_tok_s",
                      "contract_sha256": CONTRACT, "value": 100, "source_sha": "a" * 40}]
        cell_first, cell_saved = apply_baselines(
            {**night(6, 80, profile="nightly-performance"),
             "configurations": [{"id": cell_id, "workload": WORKLOAD, "outcome": "passed",
                                 "metrics": [{"workload": WORKLOAD, "metric": "prefill_tok_s",
                                              "contract_sha256": CONTRACT, "measured": 80}]}]},
            cell_base, cell_hist,
        )
        self.assertEqual(row(cell_first)["verdict"], "unconfirmed")
        lane_failed = {
            **night(7, None, outcome="failed", profile="nightly-performance"),
            "configurations": [{"id": "metal-mini", "workload": "Controlled metal · macmini-1",
                                "outcome": "failed", "metrics": []}],
        }
        cell_after_fail, _ = apply_baselines(
            {**night(8, 80, profile="nightly-performance"),
             "configurations": [{"id": cell_id, "workload": WORKLOAD, "outcome": "passed",
                                 "metrics": [{"workload": WORKLOAD, "metric": "prefill_tok_s",
                                              "contract_sha256": CONTRACT, "measured": 80}]}]},
            cell_saved, [lane_failed, cell_first, *cell_hist],
        )
        self.assertEqual(row(cell_after_fail)["verdict"], "unconfirmed")

    def test_improvements_require_two_nights_and_promote_conservatively(self):
        published = history(100, 101, 100, 101, 100)
        first, saved = apply_baselines(night(6, 120), baseline(100), published)
        self.assertEqual(row(first)["verdict"], "unconfirmed_improvement")
        self.assertNotIn("baseline_update", row(first))
        self.assertEqual(saved[0]["value"], 100)
        summary = run_summary({"schema_version": 1, "runs": [first]}, first["id"])
        self.assertIn("Unconfirmed improvement", summary)

        confirmed, promoted = apply_baselines(night(7, 115), saved, [first, *published])
        self.assertEqual(row(confirmed)["verdict"], "improved")
        self.assertEqual(row(confirmed)["baseline_update"], "promoted")
        self.assertEqual(row(confirmed)["measured"], 115)
        self.assertEqual(row(confirmed)["promoted_value"], 115)
        self.assertEqual(promoted[0]["value"], 115)

        confirmed_hi, promoted_hi = apply_baselines(night(7, 125), saved, [first, *published])
        self.assertEqual(row(confirmed_hi)["measured"], 125)
        self.assertEqual(row(confirmed_hi)["promoted_value"], 120)
        self.assertEqual(promoted_hi[0]["value"], 120)
        promoted_summary = run_summary({"schema_version": 1, "runs": [confirmed_hi]}, confirmed_hi["id"])
        self.assertIn("| Prefill throughput | Promoted | 120 tok/s |", promoted_summary)

        lat_hist = [night(n, v, metric="ttft_p95_ms") for n, v in enumerate((100, 101, 100, 101, 100), 1)][::-1]
        lat_first, lat_saved = apply_baselines(night(6, 80, metric="ttft_p95_ms"), baseline(100, "ttft_p95_ms"), lat_hist)
        self.assertEqual(row(lat_first)["verdict"], "unconfirmed_improvement")
        lat_second, lat_promoted = apply_baselines(
            night(7, 70, metric="ttft_p95_ms"), lat_saved, [lat_first, *lat_hist],
        )
        self.assertEqual(row(lat_second)["verdict"], "improved")
        self.assertEqual(row(lat_second)["measured"], 70)
        self.assertEqual(row(lat_second)["promoted_value"], 80)
        self.assertEqual(lat_promoted[0]["value"], 80)

    def test_old_baseline_sha_cannot_confirm_new_sha_improvement(self):
        published = history(100, 101, 100, 101, 100)
        same_sha = night(6, 120, sha="a" * 40)
        first, saved = apply_baselines(same_sha, baseline(100), published)
        self.assertEqual(row(first)["verdict"], "improved")
        self.assertNotIn("baseline_update", row(first))
        self.assertEqual(saved[0]["value"], 100)
        next_run, kept = apply_baselines(night(7, 120, sha="b" * 40), saved, [first, *published])
        self.assertEqual(row(next_run)["verdict"], "unconfirmed_improvement")
        self.assertNotIn("baseline_update", row(next_run))
        self.assertEqual(kept[0]["value"], 100)

    def test_issue_446_flash_next_sequence_produces_zero_false_regressions_or_ratchets(self):
        published = history(23.78, 23.90, 23.70, 23.85, 23.78)
        saved = baseline(23.78)
        for day, value in ((6, 26.32), (7, 23.06), (8, 23.95)):
            result, saved = apply_baselines(night(day, value), saved, published)
            self.assertEqual(result["outcome"], "passed")
            self.assertNotEqual(row(result)["verdict"], "regressed")
            self.assertNotIn("baseline_update", row(result))
            self.assertEqual(saved[0]["value"], 23.78)
            published = [result, *published]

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

    def test_host_provenance_persists_and_annotates_cross_host_comparisons(self):
        run_a = night(1, 100)
        run_a["configurations"][0]["host"] = "spark-001"
        run_a["configurations"][0]["metrics"][0]["host"] = "spark-001"
        seeded, saved = apply_baselines(run_a, [])
        self.assertEqual(saved[0]["host"], "spark-001")
        self.assertEqual(saved[0]["latest_passing"]["host"], "spark-001")
        self.assertNotIn("note", row(seeded))

        same_host = night(2, 99)
        same_host["configurations"][0]["host"] = "spark-001"
        same_host["configurations"][0]["metrics"][0]["host"] = "spark-001"
        res_same, saved_same = apply_baselines(same_host, saved)
        self.assertNotIn("note", row(res_same))
        self.assertEqual(saved_same[0]["latest_passing"]["host"], "spark-001")

        other_host = night(3, 98)
        other_host["configurations"][0]["host"] = "spark-002"
        other_host["configurations"][0]["metrics"][0]["host"] = "spark-002"
        res_other, saved_other = apply_baselines(other_host, saved_same)
        self.assertEqual(row(res_other)["note"], "cross-host: spark-002 vs spark-001")
        self.assertEqual(saved_other[0]["host"], "spark-001")
        self.assertEqual(saved_other[0]["latest_passing"]["host"], "spark-002")
        summary = run_summary({"schema_version": 1, "runs": [res_other]}, res_other["id"])
        self.assertIn("cross-host: spark-002 vs spark-001", summary)


if __name__ == "__main__":
    unittest.main()
