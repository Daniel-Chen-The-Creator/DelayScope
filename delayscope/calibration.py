"""Estimate peak thresholds on noise-only frames, away from evaluation seeds."""

from functools import lru_cache

import numpy as np

from .core import MAX_LAG, correlate_fast
from .detection import Calibration
from .signals import FRAME, SEED_STEP, independent_noise

CAL_SEEDS = range(20_000, 22_000)
BACKGROUNDS = {"white": CAL_SEEDS, "colored": range(22_000, 24_000)}
QUANTILE = 0.99


@lru_cache(maxsize=8)
def noise_peaks(length=FRAME, max_lag=MAX_LAG, frames=1, background="white"):
    """Maxima of complete searches after averaging, never individual lag bins."""
    # Validate geometry before allocating calibration recordings.
    Calibration(length, max_lag, 0.5, frames)
    if background not in BACKGROUNDS:
        raise ValueError("unknown noise background")
    peaks = []
    for seed in BACKGROUNDS[background]:
        scores = np.zeros(2 * max_lag + 1)
        for i in range(frames):
            x, y = independent_noise(seed + SEED_STEP * i, length, colored=background == "colored")
            _, r = correlate_fast(x, y, max_lag)
            scores += r / (np.linalg.norm(x) * np.linalg.norm(y))
        peaks.append(float(scores.max() / frames))
    return tuple(peaks)


def calibrate(length=FRAME, max_lag=MAX_LAG, frames=1, background="white"):
    """Calibrate before calling a Detector. No evaluation labels are used."""
    peaks = noise_peaks(length, max_lag, frames, background)
    cutoff = np.quantile(peaks, QUANTILE, method="linear")
    return Calibration(length, max_lag, float(cutoff), frames)
