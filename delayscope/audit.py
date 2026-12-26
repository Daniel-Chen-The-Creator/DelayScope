"""Recompute scores and benchmark medians from disk, independent of study.summarize."""

import argparse
import csv
import json
import math
from collections import defaultdict
from pathlib import Path
from statistics import median

import numpy as np

from .artifacts import EXAMPLES, FIGURES, verify_manifest
from .benchmark import BACKENDS, BATCH, CASES, REPEATS, WARMUP
from .calibration import BACKGROUNDS, QUANTILE
from .detection import Calibration, Detector, POLICIES
from .evaluation import QUANTILES
from .reference import reference_decisions
from .scenarios import BY_NAME, FRAME_COUNTS, NEGATIVES, SCENARIOS
from .signals import FRAME, independent_noise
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


def verify_fields(row, expected, label):
    for name, value in expected.items():
        actual = row[name]
        if value is None:
            ok = actual == ""
        elif isinstance(value, str):
            ok = actual == value
        else:
            ok = bool(actual) and math.isclose(float(actual), value, rel_tol=1e-12, abs_tol=1e-12)
        require(ok, f"{label}: {name} is {actual!r}, expected {value!r}")


def check_benchmark(out):
    raw = read(out / "timings.csv")
    table = read(out / "benchmark.csv")
    require(len(raw) == len(CASES) * REPEATS * len(BACKENDS), "Incomplete timings")
    require([(int(r["length"]), int(r["max_lag"])) for r in table] == CASES, "Missing case")
    for summary in table:
        length, w = int(summary["length"]), int(summary["max_lag"])
        common = dict(fft_length=fft_length(length), lag_count=2 * w + 1)
        verify_fields(summary, dict(**common, warmup=WARMUP, batches=REPEATS,
                                    calls_per_batch=BATCH), "benchmark metadata")
        for j, method in enumerate(BACKENDS):
            block = [r for r in raw if int(r["length"]) == length and int(r["max_lag"]) == w
                     and r["method"] == method]
            require([int(r["repeat"]) for r in block] == list(range(REPEATS)), "Missing repeat")
            for i, r in enumerate(block):
                verify_fields(r, dict(**common, calls=BATCH, position=(j-i) % len(BACKENDS)), method)
            times = [int(r["elapsed_ns"]) / (1000 * BATCH) for r in block]
            require(min(times) > 0, "Invalid timing")
            for suffix, q in [("_us", .5), ("_q25_us", .25), ("_q75_us", .75)]:
                verify_fields(summary, {method + suffix: np.quantile(times, q)}, method)
    print(f"Verified {len(raw)} batches across {len(table)} frame/window combinations.")


def check_calibration(out):
    rows = read(out / "calibration.csv")
    count = sum(map(len, BACKGROUNDS.values())) * len(FRAME_COUNTS)
    require(len(rows) == count, "Calibration size changed")
    thresholds = {}
    for k in FRAME_COUNTS:
        for bg, seeds in BACKGROUNDS.items():
            sub = [r for r in rows if int(r["frames"]) == k and r["background"] == bg]
            require([int(r["seed"]) for r in sub] == list(seeds), "Calibration seeds differ")
            peaks = [float(r["peak"]) for r in sub]
            require(all(-1 <= v <= 1 for v in peaks), "Invalid calibration peak")
            for index in (0, len(sub) // 2, -1):
                curves = []
                for f in range(k):
                    seed = seeds[index] + 1_000_000 * f
                    x, y = independent_noise(seed, colored=bg == "colored")
                    start = FRAME - 1 - MAX_LAG
                    r = np.correlate(y, x, "full")[start:start + 2 * MAX_LAG + 1]
                    curves.append(r / (np.linalg.norm(x) * np.linalg.norm(y)))
                expected = float(np.mean(curves, axis=0).max())
                require(math.isclose(peaks[index], expected, abs_tol=1e-12), "Calibration mismatch")
            thresholds[k, bg] = {q: float(np.percentile(peaks, q * 100)) for q in QUANTILES}
    return thresholds


def check_interval(row, name, successes, n):
    """Endpoints of a 95% score interval solve n(p_hat - p)^2 = z^2 p(1-p)."""
    if n == 0:
        verify_fields(row, {name + "_lo": None, name + "_hi": None}, name)
        return
    lo, hi = float(row[name + "_lo"]), float(row[name + "_hi"])
    require(0 <= lo <= successes / n <= hi <= 1 and lo < hi, f"Invalid {name} interval")
    for p in [lo, hi]:
        require(math.isclose(n * (successes / n - p) ** 2, 3.841458820694124 * p * (1 - p),
                             abs_tol=1e-12), f"Wrong {name} interval")


def check_trial(case, r, cutoff):
    seed = int(r["seed"])
    ref, echo = case.paths(seed)
    label = f"{case.name}/{seed}"
    verify_fields(r, dict(reference=ref, echo_at=echo), label)
    for p in POLICIES:
        if r[p + "_status"] == "ok":
            lag = int(r[p])
            require(abs(lag) <= MAX_LAG, f"Out-of-window lag at {label}")
            verify_fields(r, {p + "_ms": lag / SAMPLE_RATE * 1000,
                              p + "_abs": abs(lag-ref) if ref is not None else None}, label)
        else:
            require(r[p + "_status"] in ("flat_channel", "no_positive_peak", "weak_peak", "ambiguous"),
                    f"Unknown status at {label}")
            require(not (r[p] or r[p + "_ms"] or r[p + "_abs"]), f"Invalid lag at {label}")
    if r["strongest"]:
        peak = float(r["peak"])
        require(0 < peak <= 1 + 1e-12 and 0 <= float(r["margin"]) <= 1, f"Bad scores at {label}")
        ties = [int(v) for v in r["ties"].split("|")]
        require(min(ties, key=lambda lag: (abs(lag), lag)) == int(r["strongest"]), "Tie mismatch")
        require(r["gated"] == (r["strongest"] if peak > cutoff else ""), "Gate mismatch")
        if r["guarded"]:
            require(peak >= float(r["floor"]) - 1e-12 and peak > cutoff
                    and len(ties) == 1 and int(r["strong_peaks"]) < 3, "Guard mismatch")
    elif any(r[p] for p in POLICIES):
        raise ValueError(f"Unusable curve produced a lag at {label}")


def check_policy(case, rows, policy, summary):
    n = len(rows)
    labeled = sum(bool(r["reference"]) for r in rows)
    kept = [r for r in rows if r[policy]]
    errors = [int(r[policy])-int(r["reference"]) for r in kept if r["reference"]]
    magnitudes = list(map(abs, errors))
    exact = {r["seed"] for r in kept if r["reference"] == r[policy]}
    baseline = {r["seed"] for r in rows if r["reference"] and r["reference"] == r["strongest"]}
    near = sum(e <= 1 for e in magnitudes)
    values = dict(**case.fields(), policy=policy, total=n, labeled=labeled, accepted=len(kept),
                  rejected=n-len(kept), coverage=len(kept)/n, exact=len(exact),
                  within_one=near, exact_rate=len(exact)/labeled if labeled else None,
                  within_one_rate=near/labeled if labeled else None,
                  accuracy_if_accepted=len(exact)/len(errors) if errors else None,
                  false_accept_rate=len(kept)/n if case.source in NEGATIVES else None,
                  premature=sum(e < 0 for e in errors) if labeled else None,
                  echo_hits=sum(r[policy] == r["echo_at"] for r in kept) if case.gain else None,
                  mean_abs=sum(magnitudes)/len(errors) if errors else None,
                  median_abs=median(magnitudes) if errors else None,
                  p95_abs=np.quantile(magnitudes, .95) if errors else None,
                  p99_abs=np.quantile(magnitudes, .99) if errors else None,
                  max_abs=max(magnitudes, default=None),
                  wins_vs_strongest=len(exact-baseline), losses_vs_strongest=len(baseline-exact),
                  ambiguous=sum(r[policy + "_status"] == "ambiguous" for r in rows),
                  weak=sum(r[policy + "_status"] == "weak_peak" for r in rows))
    verify_fields(summary, values, f"{case.name}/{policy}")
    check_interval(summary, "coverage", len(kept), n)
    check_interval(summary, "exact", len(exact), labeled)


def check_followup(out, *, full=False):
    thresholds = check_calibration(out)
    sums = read(out / "policies.csv")
    scans = read(out / "thresholds.csv")
    require(len(sums) == len(SCENARIOS) * len(POLICIES), "Wrong number of policy summaries")
    require(len(scans) == len(SCENARIOS) * len(QUANTILES) * len(BACKGROUNDS),
            "Wrong number of thresholds")
    by_policy = {(r["case"], r["policy"]): r for r in sums}
    by_q = {(r["case"], r["background"], float(r["quantile"])): r for r in scans}
    require(len(by_q) == len(scans) and len(by_policy) == len(sums), "Duplicate summary")
    total, max_peak_delta = 0, 0.
    for scene in sorted({s.scene for s in SCENARIOS}):
        cases = defaultdict(list)
        for row in read(out / "decisions" / (scene + ".csv")):
            cases[row["case"]].append(row)
        require(set(cases) == {s.name for s in SCENARIOS if s.scene == scene}, "Unknown case")
        for name, rows in cases.items():
            case = BY_NAME[name]
            require([int(r["seed"]) for r in rows] == list(case.seeds), f"Incomplete {name}")
            cuts = thresholds[case.frames, "white"]
            for r in rows:
                check_trial(case, r, cuts[QUANTILE])
                if full:
                    sample = case.pair(int(r["seed"]))
                    result = reference_decisions(*sample, cuts[QUANTILE])
                    verify_fields(r, result, f"{name}/{r['seed']}")
                    if result["peak"] is not None:
                        delta = abs(float(r["peak"]) - result["peak"])
                        max_peak_delta = max(max_peak_delta, delta)
            for policy in POLICIES:
                check_policy(case, rows, policy, by_policy[name, policy])
            labeled = sum(bool(r["reference"]) for r in rows)
            for bg in BACKGROUNDS:
                for q, cut in thresholds[case.frames, bg].items():
                    kept = [r for r in rows if r["peak"] and float(r["peak"]) > cut]
                    hits = sum(r["reference"] == r["strongest"] for r in kept)
                    values = dict(cutoff=cut, total=len(rows), accepted=len(kept),
                                  coverage=len(kept)/len(rows), exact=hits,
                                  exact_rate=hits/labeled if labeled else None,
                                  accuracy_if_accepted=hits/len(kept) if kept and labeled else None)
                    verify_fields(by_q[name, bg, q], values, name)

            # Replay the first and last record of every condition from independent inputs.
            detector = Detector(Calibration(FRAME, MAX_LAG, cuts[QUANTILE], case.frames), "fft")
            for r in [rows[0], rows[-1]]:
                decision = detector(*case.pair(int(r["seed"])))
                verify_fields(r, dict(peak=decision.profile.peak, margin=decision.strongest.margin,
                                     floor=decision.floor, strong_peaks=decision.strong_peaks), name)
                for p in POLICIES:
                    got = decision.by_name(p)
                    verify_fields(r, {p: got.samples, p + "_status": got.status}, name)
            total += len(rows)
    print(f"Verified {total} follow-up pairs, {len(sums)} policy rows and {len(scans)} threshold rows.")
    if full:
        print(f"Rechecked {total * len(POLICIES)} decisions using full correlation. "
              f"Maximum normalized peak difference {max_peak_delta:.3g}.")
    return thresholds


def check_examples(out, thresholds):
    figures = out / "figures"
    for name in EXAMPLES:
        x, y = np.loadtxt(figures / (name + "_xy.csv"), delimiter=",", skiprows=1).T
        k, direct, fft, fast = np.loadtxt(figures / (name + ".csv"), delimiter=",", skiprows=1).T
        np.testing.assert_array_equal(k, np.arange(-MAX_LAG, MAX_LAG + 1))
        expected = np.correlate(y, x, mode="full")[len(x) - 1 + k.astype(int)]
        for arr in (direct, fft, fast):
            np.testing.assert_allclose(expected, arr, rtol=1e-12, atol=1e-9)
    for name in FIGURES:
        require((figures / (name + ".png")).read_bytes().startswith(b"\x89PNG"), "Bad plot")
    require((out / "pdf" / "DelayScope.pdf").read_bytes().startswith(b"%PDF"), "Bad report")
    info = json.loads((out / "run.json").read_text(encoding="utf-8"))
    require(info["pairs"] == len(CONDITIONS) * len(SEEDS), "Wrong pair count")
    for bg, seeds in BACKGROUNDS.items():
        cal = info["calibration"][bg]
        require(cal["seeds"] == [min(seeds), max(seeds)] and cal["quantile"] == QUANTILE,
                "Wrong calibration metadata")
        for k in FRAME_COUNTS:
            require(math.isclose(cal["cutoff_by_frames"][str(k)], thresholds[k, bg][QUANTILE],
                                 abs_tol=1e-12), "Inconsistent saved cutoff")
    follow = info["followup"]
    require(follow["pairs"] == sum(len(s.seeds) for s in SCENARIOS), "Wrong follow-up size")
    require(follow["frame_pairs"] == sum(len(s.seeds)*s.frames for s in SCENARIOS),
            "Wrong frame count")
    require(follow["scenarios"] == [s.fields() for s in SCENARIOS], "Inconsistent scenarios")
    print("Verified four signal pairs against NumPy full correlation and checked artifact headers.")


def audit(out, *, full=False):
    check_scores(out)
    check_benchmark(out)
    thresholds = check_followup(out, full=full)
    check_examples(out, thresholds)
    verify_manifest(out)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("out", type=Path, help="directory containing the generated study")
    parser.add_argument("--full", action="store_true",
                        help="recompute each follow-up decision with full linear correlation")
    args = parser.parse_args()
    audit(args.out, full=args.full)
