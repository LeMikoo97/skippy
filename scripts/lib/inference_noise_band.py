"""Derive per-series noise bands from recently published nightly runs.

A series is one configuration, workload and metric. Its night-to-night changes
are the relative differences between consecutive published measurements that
share a workload fingerprint. Comparing a run with its saved baseline is the
same kind of difference, so the band scales the robust spread of those changes.
"""

from decimal import Decimal
from statistics import median

# N: recent earlier scheduled runs (latest attempt of each) that supply night-to-night changes.
NOISE_RUNS = 14
# k: robust standard deviations of night-to-night change a regression must exceed.
NOISE_SPREADS = Decimal(3)
# Series with fewer changes are reported without failing the nightly.
MIN_CHANGES = 4
# Scales the median absolute change to a normal standard deviation.
MAD_SCALE = Decimal("1.4826")
# A regression fails only when the previous scheduled run also exceeded the band.
CONFIRM = True


def run_and_attempt(run_id):
    """Split a published run id of the form <run>-<attempt>."""
    number, _, attempt = run_id.rpartition("-")
    return number, int(attempt)


def earlier_runs(history, current_id):
    """Keep the latest attempt of each earlier scheduled run, newest first.

    Earlier attempts of the current run, and superseded attempts of other runs,
    neither confirm a regression nor add changes to the noise window.
    """
    current, _ = run_and_attempt(current_id)
    latest = {}
    for run in history:
        number, attempt = run_and_attempt(run["id"])
        if number != current and (number not in latest or attempt > run_and_attempt(latest[number]["id"])[1]):
            latest[number] = run
    return [run for run in history if latest.get(run_and_attempt(run["id"])[0]) is run]


def nightly_changes(history, metrics):
    """Return relative changes per series from newest-first published runs."""
    changes, previous = {}, {}
    for run in reversed(history[:NOISE_RUNS]):
        for config in run["configurations"]:
            if config["outcome"] != "passed":
                continue
            for row in config["metrics"]:
                if row["metric"] not in metrics or row["measured"] is None:
                    continue
                key = config["id"], row["workload"], row["metric"]
                value = Decimal(str(row["measured"]))
                contract, prior = previous.get(key, (None, None))
                if prior and contract == row.get("contract_sha256"):
                    changes.setdefault(key, []).append((value - prior) / prior)
                previous[key] = row.get("contract_sha256"), value
    return changes


def latest_measurements(history, metrics):
    """Return the most recent published run's comparable measurements per series."""
    if not history:
        return {}
    return {
        (config["id"], row["workload"], row["metric"]): (row.get("contract_sha256"), row["measured"])
        for config in history[0]["configurations"] if config["outcome"] == "passed"
        for row in config["metrics"] if row["metric"] in metrics and row["measured"] is not None
    }


def noise_band(changes, tolerance):
    """Return the band for one series, or its change count when too short."""
    if len(changes) < MIN_CHANGES:
        return {"band": None, "changes": len(changes)}
    spread = MAD_SCALE * median(abs(change) for change in changes)
    band = max(Decimal(tolerance), NOISE_SPREADS * spread)
    return {"band": float(band), "spread": float(spread), "changes": len(changes)}


def describe(tolerance):
    floor = f"{tolerance * 100:.0f}%"
    return (f"A change counts as a regression or improvement only beyond its noise band: the larger "
            f"of the {floor} tolerance and {NOISE_SPREADS} robust standard deviations of that "
            f"series' night-to-night change across the last {NOISE_RUNS} scheduled runs. Changes "
            f"beyond {floor} but inside the band are shown as within noise. A regression fails "
            + ("only when the previous nightly also exceeded the band. " if CONFIRM else "the run. ")
            + f"Series with fewer than {MIN_CHANGES} comparable changes report regressions as "
            "inconclusive without failing.")
