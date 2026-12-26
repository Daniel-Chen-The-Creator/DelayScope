"""Paired follow-up experiment with scores, false accepts and coverage."""

import csv
import math
from contextlib import ExitStack
from statistics import NormalDist

import numpy as np

from .calibration import BACKGROUNDS, QUANTILE, calibrate, noise_peaks
from .detection import POLICIES, Detector
from .scenarios import FRAME_COUNTS, NEGATIVES, SCENARIOS
from .study import write_csv
from .signals import FRAME
from .core import MAX_LAG

QUANTILES = (.90, .95, .975, QUANTILE, .995, .999)


def measure(detectors, x, y):
    """Compare three independent correlation implementations before any scoring."""
    result = detectors[0](x, y)
    for detector in detectors[1:]:
        other = detector(x, y)
        if result.strongest.tied_lags != other.strongest.tied_lags:
            raise ValueError(f"{detector.backend} disagrees on tied peaks")
        for p in POLICIES:
            a, b = result.by_name(p), other.by_name(p)
            if (a.samples, a.status) != (b.samples, b.status):
                raise ValueError(f"{detector.backend} disagrees on {p}: {a} vs {b}")
        if (result.profile.scores is None) != (other.profile.scores is None):
            raise ValueError(f"{detector.backend} disagrees on curve availability")
        if result.profile.scores is not None:
            delta = np.max(np.abs(result.profile.scores - other.profile.scores))
            if not np.isfinite(delta) or delta > 1e-12:
                raise ValueError(f"Normalized correlation difference of {delta}")
    return result


def trial(case, seed, detectors):
    x, y = case.pair(seed)
    try:
        decisions = measure(detectors, x, y)
    except ValueError as exc:
        raise ValueError(f"{case.name} seed {seed}: {exc}") from exc
    ref, echo = case.paths(seed)
    row = dict(case=case.name, seed=seed, reference=ref, echo_at=echo,
               peak=decisions.profile.peak, margin=decisions.strongest.margin,
               floor=decisions.floor, strong_peaks=decisions.strong_peaks,
               ties="|".join(map(str, decisions.strongest.tied_lags)))
    for p in POLICIES:
        result = decisions.by_name(p)
        row[p] = result.samples
        row[p + "_ms"] = result.milliseconds
        row[p + "_status"] = result.status
        row[p + "_abs"] = (abs(result.samples - ref)
                           if result.valid and ref is not None else None)
    return row


def _rate(num, den):
    return num / den if den else None


def wilson(hits, n):
    """Two-sided 95% Wilson interval for one rate in one condition."""
    if not n:
        return None, None
    z = NormalDist().inv_cdf(.975)
    p = hits / n
    center = (hits + .5 * z**2) / (n + z**2)
    radius = z * math.sqrt(n * p * (1 - p) + .25 * z**2) / (n + z**2)
    return (0. if hits == 0 else center - radius, 1. if hits == n else center + radius)


def summarize_policy(case, rows, policy):
    """The scoring labels never decide when to abstain."""
    total = len(rows)
    labeled = sum(r["reference"] is not None for r in rows)
    accepted = sum(r[policy] is not None for r in rows)
    errors = [r[policy + "_abs"] for r in rows if r[policy + "_abs"] is not None]
    hits = errors.count(0)
    near = hits + errors.count(1)
    echo_hits = (sum(r[policy] == r["echo_at"] for r in rows if r["echo_at"] is not None)
                 if case.gain else None)
    early = sum(r[policy] < r["reference"] for r in rows if r[policy + "_abs"] is not None)
    wins = sum(r[policy + "_abs"] == 0 and r["strongest_abs"] != 0 for r in rows)
    losses = sum(r[policy + "_abs"] != 0 and r["strongest_abs"] == 0 for r in rows)
    median, p95, p99 = (np.percentile(errors, [50, 95, 99], method="linear")
                        if errors else (None, None, None))
    coverage_lo, coverage_hi = wilson(accepted, total)
    exact_lo, exact_hi = wilson(hits, labeled)
    return dict(**case.fields(), policy=policy, total=total, labeled=labeled,
                accepted=accepted, coverage=accepted / total, rejected=total - accepted,
                coverage_lo=coverage_lo, coverage_hi=coverage_hi,
                exact=hits, exact_rate=_rate(hits, labeled), exact_lo=exact_lo, exact_hi=exact_hi,
                within_one=near, within_one_rate=_rate(near, labeled),
                accuracy_if_accepted=_rate(hits, len(errors)),
                false_accept_rate=accepted / total if case.source in NEGATIVES else None,
                premature=early if labeled else None, echo_hits=echo_hits,
                mean_abs=float(np.mean(errors)) if errors else None, median_abs=median,
                p95_abs=p95, p99_abs=p99, max_abs=max(errors, default=None),
                wins_vs_strongest=wins, losses_vs_strongest=losses,
                weak=sum(r[policy + "_status"] == "weak_peak" for r in rows),
                ambiguous=sum(r[policy + "_status"] == "ambiguous" for r in rows))


def threshold_sweep(case, rows, thresholds, background="white"):
    """Ablation: change only the strongest-peak cutoff. Keep all frames paired."""
    labeled = sum(r["reference"] is not None for r in rows)
    for quantile, cutoff in thresholds:
        kept = [r for r in rows if r["peak"] is not None and r["peak"] > cutoff]
        exact = sum(r["strongest_abs"] == 0 for r in kept)
        yield dict(case=case.name, background=background, quantile=quantile, cutoff=cutoff, total=len(rows),
                   accepted=len(kept), coverage=len(kept) / len(rows),
                   exact=exact, exact_rate=_rate(exact, labeled),
                   accuracy_if_accepted=_rate(exact, len(kept)) if labeled else None)


def run_evaluation(out):
    """Save one wide row per frame only after all backends agree."""
    folder = out / "decisions"
    folder.mkdir(exist_ok=True, parents=True)
    thresholds, detectors, calibration = {}, {}, []
    for count in FRAME_COUNTS:
        for background, seeds in BACKGROUNDS.items():
            peaks = noise_peaks(FRAME, MAX_LAG, count, background)
            calibration.extend(dict(background=background, frames=count, seed=s, peak=v)
                               for s, v in zip(seeds, peaks, strict=True))
            thresholds[count, background] = [(p, float(np.quantile(peaks, p))) for p in QUANTILES]
        cal = calibrate(frames=count)
        detectors[count] = [Detector(cal, backend) for backend in ("fast", "direct", "fft")]
    write_csv(out / "calibration.csv", calibration)
    summary, sweep = [], []
    with ExitStack() as stack:
        writers = {}
        for case in SCENARIOS:
            rows = [trial(case, seed, detectors[case.frames]) for seed in case.seeds]
            if case.scene not in writers:
                file = stack.enter_context((folder / (case.scene + ".csv")).open(
                    "w", encoding="utf-8", newline=""))
                writer = csv.DictWriter(file, fieldnames=rows[0].keys(), lineterminator="\n")
                writers[case.scene] = writer
                writer.writeheader()
            writers[case.scene].writerows(rows)
            summary.extend(summarize_policy(case, rows, p) for p in POLICIES)
            for background in BACKGROUNDS:
                cuts = thresholds[case.frames, background]
                sweep.extend(threshold_sweep(case, rows, cuts, background))
    write_csv(out / "policies.csv", summary)
    write_csv(out / "thresholds.csv", sweep)
    return summary, sweep


def matched_counts(rows, gain, policy):
    """The no-echo control shares the first delay as well as each draw."""
    index = {r["frames"]: r for r in rows if r["scene"] == "block_echo"
             and r["echo_gain"] == gain and r["policy"] == policy}
    return [index[f] for f in FRAME_COUNTS]
