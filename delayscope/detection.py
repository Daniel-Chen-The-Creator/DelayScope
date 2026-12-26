"""Separate the numerical correlation backend from the delay decision.

A detector is configured once with a threshold and a geometry. It never
receives a reference delay, a random seed, or a synthetic scenario.
"""

from dataclasses import dataclass
from numbers import Integral, Real

import numpy as np

from .core import (MAX_LAG, SAMPLE_RATE, TIE_RTOL, Estimate, Profile, _KERNELS,
                   _block_profile, _profile)

POLICIES = ("strongest", "gated", "half", "guarded")


@dataclass(frozen=True)
class Calibration:
    """A noise-only peak cutoff for one frame length and searched window."""
    length: int
    max_lag: int
    cutoff: float
    frames: int = 1

    def __post_init__(self):
        if any(isinstance(n, bool) or not isinstance(n, Integral)
               for n in (self.length, self.max_lag, self.frames)):
            raise ValueError("geometry must use integers")
        if not isinstance(self.cutoff, Real) or isinstance(self.cutoff, bool):
            raise ValueError("cutoff must be a real value")
        if not (0 <= self.max_lag < self.length and 0 < self.cutoff < 1 and self.frames > 0):
            raise ValueError("invalid calibration geometry or cutoff")


@dataclass(frozen=True)
class Decisions:
    profile: Profile
    gated: Estimate
    half: Estimate
    guarded: Estimate
    floor: float | None = None
    strong_peaks: int = 0

    @property
    def strongest(self):
        return self.profile.best

    def by_name(self, policy):
        if policy not in POLICIES:
            raise ValueError(f"Unknown policy {policy}")
        return getattr(self, policy)


def local_maxima(scores):
    """Indices of positive peaks, including either boundary, with stable plateaus.

    Consecutive equal bins belong to one peak. For a plateau take the left
    edge, which is the earliest possible arrival on that plateau.
    """
    adjacent = np.diff(scores)
    edges = np.flatnonzero(np.abs(adjacent) > TIE_RTOL)
    starts = np.r_[0, edges + 1]
    rising = np.r_[True, adjacent[edges] > 0]
    falling = np.r_[adjacent[edges] < 0, True]
    return starts[rising & falling & (scores[starts] > TIE_RTOL)]


def _arrival(index, w, rate):
    k = int(index) - int(w)
    return Estimate("ok", k, 1000.0 * k / float(rate))


@dataclass(frozen=True)
class Detector:
    """Evaluate four decision rules on one normalized correlation curve.

    The default guarded rule excludes weak, repeated or indistinguishable
    maxima. For sufficiently isolated peaks it looks for the first plausible
    arrival. Peak separation is a diagnostic of the strongest bin only.
    """
    calibration: Calibration
    backend: str = "fast"
    min_fraction: float = 0.25

    def __post_init__(self):
        if self.backend not in _KERNELS:
            raise ValueError("unknown correlation backend")
        if (not isinstance(self.min_fraction, Real) or isinstance(self.min_fraction, bool)
                or not 0 < self.min_fraction <= 1):
            raise ValueError("min_fraction must be in (0, 1]")

    def __call__(self, x, y, sample_rate=SAMPLE_RATE, max_lag=MAX_LAG):
        build = _block_profile if self.calibration.frames > 1 else _profile
        profile = build(_KERNELS[self.backend], x, y, sample_rate, max_lag)
        best = profile.best
        if not best.valid:
            return Decisions(profile, best, best, best)
        scores, peak = profile.scores, profile.peak
        peaks = local_maxima(scores)
        heights = scores[peaks]
        candidates = peaks[heights >= 0.5 * peak - TIE_RTOL]
        half = (_arrival(candidates[0], max_lag, sample_rate) if candidates.size
                else Estimate("ambiguous"))
        strong = int(np.count_nonzero(heights >= 0.9 * peak - TIE_RTOL))

        cal = self.calibration
        expected = (cal.length,) if cal.frames == 1 else (cal.frames, cal.length)
        if np.shape(x) != expected or max_lag != cal.max_lag:
            invalid = Estimate("uncalibrated")
            return Decisions(profile, invalid, half, invalid, strong_peaks=strong)

        # This simple gate tests peak strength, not path identity.
        gated = best if peak > cal.cutoff else Estimate("weak_peak")
        # A robust scale estimate also guards against a wide noise background.
        mad = float(np.median(np.abs(scores - np.median(scores))))
        floor = max(cal.cutoff, 3.5 * 1.4826 * mad, self.min_fraction * peak)
        if strong >= 3 or len(best.tied_lags) > 1:
            guarded = Estimate("ambiguous")
        elif not gated.valid or peak < floor - TIE_RTOL:
            guarded = Estimate("weak_peak")
        else:
            eligible = peaks[(heights > cal.cutoff) & (heights >= floor - TIE_RTOL)]
            guarded = (_arrival(eligible[0], max_lag, sample_rate) if eligible.size
                       else Estimate("weak_peak"))
        return Decisions(profile, gated, half, guarded, floor, strong)
