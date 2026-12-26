"""Recompute scores and benchmark medians from disk, independent of study.summarize."""

import csv
import json
import math
import sys
from collections import defaultdict
from pathlib import Path
from statistics import median

import numpy as np

from .benchmark import BATCH, LENGTHS, REPEATS
from .core import MAX_LAG, SAMPLE_RATE, fft_length
from .study import CONDITIONS, ECHO_PATH, SEEDS


def require(ok, message):
    if not ok:
        raise ValueError(message)


def read(path):
    with path.open(encoding="utf-8", newline="") as file:
        return list(csv.DictReader(file))


def key(row):
    return row["scene"], str(row["snr_db"]), str(row["echo_gain"])


def check_scores(out):
    rows = read(out / "trials.csv")
    table = read(out / "summary.csv")
    grouped = defaultdict(dict)
    for r in rows:
        group = key(r), r["method"]
        seed = int(r["seed"])
        require(seed not in grouped[group], f"Duplicate row {group}, {seed}")
        grouped[group][seed] = r
        if r["status"] == "ok":
            lag = int(r["samples"])
            require(abs(lag) <= MAX_LAG, "Lag outside search window")
            require(float(r["ms"]) == 1000 * lag / SAMPLE_RATE, "Wrong time conversion")
            require(0 <= float(r["margin"]) <= 1, "Margin out of range")
            require(abs(int(r["reference"]) - lag) == int(r["abs_error"]), "Scoring error")
        else:
            require(all(not r[k] for k in ["samples", "ms", "margin", "abs_error", "tied_lags"]),
                    "Invalid estimate carries a value")

    expected = {(key(c.fields()), m) for c in CONDITIONS for m in ("direct", "fft")}
    require(set(grouped) == expected and len(table) == len(expected)
            and {(key(r), r["method"]) for r in table} == expected, "Condition mismatch")
    for summary in table:
        group = key(summary), summary["method"]
        block = grouped[group]
        require(block.keys() == set(SEEDS), f"Missing seed in {group}")
        for seed, row in block.items():
            other = grouped[group[0], "fft"][seed]
            for field in ("reference", "samples", "status", "tied_lags"):
                require(row[field] == other[field], f"Pair mismatch at {seed}, {field}")
            if row["margin"]:
                require(math.isclose(float(row["margin"]), float(other["margin"]), abs_tol=1e-11),
                        "Inconsistent margins")
        errors = [int(r["abs_error"]) for r in block.values() if r["abs_error"]]
        margins = [float(r["margin"]) for r in block.values() if r["margin"]]
        labeled = sum(bool(r["reference"]) for r in block.values())
        valid = sum(r["status"] == "ok" for r in block.values())
        hits = errors.count(0)
        near = hits + errors.count(1)
        fields = dict(total=len(block), valid=valid, valid_rate=valid / len(block),
                      labeled=labeled, scored=len(errors), exact=hits, within_one=near,
                      exact_rate=hits / labeled if labeled else None,
                      within_one_rate=near / labeled if labeled else None,
                      mean_abs=sum(errors) / len(errors) if errors else None,
                      median_abs=median(errors) if errors else None,
                      p95_abs=np.quantile(errors, .95) if errors else None,
                      median_margin=median(margins) if margins else None)
        fields["echo_hits"] = (sum(r["samples"] == str(ECHO_PATH) for r in block.values())
                               if summary["scene"] == "echo" else None)
        for field, value in fields.items():
            if value is None:
                require(summary[field] == "", f"Expected missing {field}")
            else:
                require(math.isclose(float(summary[field]), value, rel_tol=1e-12, abs_tol=1e-12),
                        f"Wrong {field} for {group}")
    print(f"Verified {len(rows)} estimates and {len(table)} summaries.")


def check_benchmark(out):
    raw = read(out / "timings.csv")
    table = read(out / "benchmark.csv")
    require(len(raw) == len(LENGTHS) * REPEATS * 2, "Incomplete timings")
    require([int(row["length"]) for row in table] == list(LENGTHS), "Missing length")
    for summary in table:
        length = int(summary["length"])
        require(int(summary["fft_length"]) == fft_length(length), "Wrong FFT length")
        for method in ("direct", "fft"):
            block = [r for r in raw if int(r["length"]) == length and r["method"] == method]
            require([int(r["repeat"]) for r in block] == list(range(REPEATS)), "Missing repeat")
            times = [int(r["elapsed_ns"]) / (1000 * BATCH) for r in block]
            require(min(times) > 0 and median(times) == float(summary[method + "_us"]),
                    "Wrong runtime median")
    print(f"Verified {len(raw)} timing batches across {len(table)} frame lengths.")


def check_examples(out):
    figures = out / "figures"
    for name in ("waveforms", "tone", "echo", "failure"):
        x, y = np.loadtxt(figures / (name + "_xy.csv"), delimiter=",", skiprows=1).T
        k, direct, fft = np.loadtxt(figures / (name + ".csv"), delimiter=",", skiprows=1).T
        np.testing.assert_array_equal(k, np.arange(-MAX_LAG, MAX_LAG + 1))
        expected = np.correlate(y, x, mode="full")[len(x) - 1 + k.astype(int)]
        for arr in (direct, fft):
            np.testing.assert_allclose(expected, arr, rtol=1e-12, atol=1e-9)
    for name in ("waveforms", "tone", "echo", "failure", "noise", "timing"):
        require((figures / (name + ".png")).read_bytes().startswith(b"\x89PNG"), "Bad plot")
    require((out / "pdf" / "DelayScope.pdf").read_bytes().startswith(b"%PDF"), "Bad report")
    info = json.loads((out / "run.json").read_text(encoding="utf-8"))
    require(info["pairs"] == len(CONDITIONS) * len(SEEDS), "Wrong pair count")
    print("Verified four signal pairs against NumPy full correlation and checked artifact headers.")


def audit(out):
    check_scores(out)
    check_benchmark(out)
    check_examples(out)


if __name__ == "__main__":
    audit(Path(sys.argv[1]))
