"""Fixed experiments, paired scoring and CSV output."""

import csv
from collections import defaultdict
from dataclasses import dataclass

import numpy as np

from .core import MAX_LAG, estimate_direct, estimate_fft
from .signals import FRAME, recording

METHODS = {"direct": estimate_direct, "fft": estimate_fft}
SNR_LEVELS = (-10, -5, 0, 5, 10, 20, None)
GAINS = (0.0, 0.5, 0.9, 1.0, 1.1, 1.5)
DIRECT_PATH, ECHO_PATH = 6, 22
FIRST_SEED = 10_000
COUNT = 8 * (2 * MAX_LAG + 1)
SEEDS = range(FIRST_SEED, FIRST_SEED + COUNT)


@dataclass(frozen=True)
class Condition:
    scene: str
    snr_db: int | None = None
    gain: float = 0.0

    def fields(self):
        return dict(scene=self.scene, snr_db="clean" if self.snr_db is None else self.snr_db,
                    echo_gain=self.gain if self.scene == "echo" else "")


CONDITIONS = (
    [Condition("noise", db) for db in SNR_LEVELS]
    + [Condition("dropout", db) for db in SNR_LEVELS]
    + [Condition("tone", db) for db in (10, None)]
    + [Condition("echo", gain=g) for g in GAINS]
    + [Condition("outside"), Condition("silence")]
)


def make_trial(condition, seed):
    """Balance signed delays exactly across each complete test sweep."""
    delay = (seed - FIRST_SEED) % (2 * MAX_LAG + 1) - MAX_LAG
    if condition.scene == "echo":
        delay = DIRECT_PATH
    elif condition.scene == "outside":
        delay = 42
    elif condition.scene == "silence":
        return np.zeros(FRAME), np.zeros(FRAME), None
    x, y = recording(seed, delay, snr_db=condition.snr_db, tone=condition.scene == "tone",
                     echo_delay=ECHO_PATH, echo_gain=condition.gain,
                     dropout=condition.scene == "dropout")
    return x, y, delay


def score(condition, seed):
    x, y, reference = make_trial(condition, seed)
    # Both methods see the very same arrays. Reference enters only the score.
    for method, estimate in METHODS.items():
        result = estimate(x, y)
        error = None
        if reference is not None and result.valid:
            error = abs(result.samples - reference)
        yield dict(**condition.fields(), seed=seed, reference=reference, method=method,
                   status=result.status, samples=result.samples, ms=result.milliseconds,
                   margin=result.margin, tied_lags="|".join(map(str, result.tied_lags)),
                   abs_error=error)


def summarize(rows):
    """Hit rates use every labeled trial. Percentiles use valid labeled rows only."""
    total = len(rows)
    valid = sum(r["status"] == "ok" for r in rows)
    labeled = sum(r["reference"] is not None for r in rows)
    errors = np.array([r["abs_error"] for r in rows if r["abs_error"] is not None])
    margins = [r["margin"] for r in rows if r["margin"] is not None]
    exact = int(np.sum(errors == 0))
    near = int(np.sum(errors <= 1))
    return dict(total=total, valid=valid, valid_rate=valid / total, labeled=labeled,
                scored=len(errors), exact=exact, exact_rate=exact / labeled if labeled else None,
                within_one=near, within_one_rate=near / labeled if labeled else None,
                mean_abs=float(np.mean(errors)) if errors.size else None,
                median_abs=float(np.median(errors)) if errors.size else None,
                p95_abs=float(np.percentile(errors, 95, method="linear")) if errors.size else None,
                median_margin=float(np.median(margins)) if margins else None)


def write_csv(path, rows):
    # Preserve the original v1 CSV byte format for exact replay comparisons.
    end = "\r\n" if path.name in ("trials.csv", "summary.csv") else "\n"
    with path.open("w", encoding="utf-8", newline="") as file:
        writer = csv.DictWriter(file, fieldnames=rows[0].keys(), lineterminator=end)
        writer.writeheader()
        writer.writerows(rows)


def run_study(out):
    out.mkdir(parents=True, exist_ok=True)
    trials, summaries = [], []
    for condition in CONDITIONS:
        groups = defaultdict(list)
        for seed in SEEDS:
            pair = list(score(condition, seed))
            trials.extend(pair)
            for row in pair:
                groups[row["method"]].append(row)
            for key in ("status", "samples", "tied_lags"):
                if pair[0][key] != pair[1][key]:
                    raise RuntimeError(f"Disagreement on {key}: {pair}")
        for name, rows in groups.items():
            echo_hits = (sum(r["samples"] == ECHO_PATH for r in rows)
                         if condition.scene == "echo" else None)
            summaries.append(dict(**condition.fields(), method=name,
                                  **summarize(rows), echo_hits=echo_hits))
    write_csv(out / "trials.csv", trials)
    write_csv(out / "summary.csv", summaries)
    return trials, summaries
