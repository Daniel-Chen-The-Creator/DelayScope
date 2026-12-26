"""Slow, independent checks for the fixed follow-up protocol.

This module intentionally avoids the estimator kernels and decision functions.
It reconstructs the signed window from full correlation, walks the bins from
left to right, and returns the expected CSV fields for an optional full audit.
"""

from statistics import median

import numpy as np

from .core import MAX_LAG

EPS = 1e-12
RULES = ("strongest", "gated", "half", "guarded")


def _peaks(scores):
    """Scan contiguous plateaus without using the vectorized peak picker."""
    i = 0
    while i < len(scores):
        last = i
        while last + 1 < len(scores) and abs(scores[last + 1] - scores[last]) <= EPS:
            last += 1
        left = scores[i - 1] if i else -np.inf
        right = scores[last + 1] if last + 1 < len(scores) else -np.inf
        if scores[i] > EPS and left < scores[i] and scores[last] > right:
            yield i - len(scores) // 2, scores[i]
        i = last + 1


def reference_decisions(x, y, cutoff):
    """Check only the published geometry, default rules and synthetic inputs."""
    result = dict(peak=None, margin=None, floor=None, strong_peaks=0, ties="")
    for rule in RULES:
        result[rule] = None
        result[rule + "_status"] = "flat_channel"
    curves = []
    for a, b in zip(np.atleast_2d(x), np.atleast_2d(y), strict=True):
        if np.ptp(a) == 0 or np.ptp(b) == 0:
            return result
        center = len(a) - 1
        raw = np.correlate(b, a, mode="full")[center - MAX_LAG:center + MAX_LAG + 1]
        curves.append(raw / np.sqrt(np.dot(a, a) * np.dot(b, b)))
    scores = np.mean(curves, axis=0).tolist()
    peak, runner_up = sorted(scores, reverse=True)[:2]
    result["peak"] = peak
    if peak <= EPS:
        for rule in RULES:
            result[rule + "_status"] = "no_positive_peak"
        return result

    def accept(rule, lag):
        result[rule] = lag
        result[rule + "_status"] = "ok"

    tied = [i - MAX_LAG for i, v in enumerate(scores) if peak - v <= EPS]
    best = sorted(tied, key=lambda k: (abs(k), k))[0]
    result["ties"] = "|".join(map(str, tied))
    result["margin"] = 0. if len(tied) > 1 else 1 - max(0., runner_up) / peak
    accept("strongest", best)
    result["gated_status"] = "weak_peak"
    if peak > cutoff:
        accept("gated", best)

    peaks = list(_peaks(scores))
    result["half_status"] = "ambiguous"
    for lag, height in peaks:
        if height >= peak / 2 - EPS:
            accept("half", lag)
            break
    center = median(scores)
    scale = median(abs(v - center) for v in scores)
    floor = max(cutoff, 3.5 * 1.4826 * scale, peak / 4)
    result["floor"] = floor
    result["strong_peaks"] = sum(v >= .9 * peak - EPS for _, v in peaks)
    if len(tied) > 1 or result["strong_peaks"] >= 3:
        result["guarded_status"] = "ambiguous"
    else:
        result["guarded_status"] = "weak_peak"
        for lag, height in peaks:
            if height > cutoff and height >= floor - EPS:
                accept("guarded", lag)
                break
    return result
